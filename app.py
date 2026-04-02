# app.py
import os
import shutil
import numpy as np
import nibabel as nib
import cv2
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename

# Try to import tensorflow locally (the server where you run this must have TF)
try:
    from tensorflow.keras.models import load_model
except Exception as e:
    raise RuntimeError("TensorFlow/Keras is required to run this app. Install it in your environment.") from e

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['RESULT_FOLDER'] = 'static/results'
app.config['MODEL_PATH'] = os.path.join('model', 'model.keras')  # or model.h5

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)

# -----------------------------------------------------------------------------
# Load model and inspect input/output shapes
# -----------------------------------------------------------------------------
print("Loading model from:", app.config['MODEL_PATH'])
model = load_model(app.config['MODEL_PATH'], compile=False)
print("Model loaded.")
model_input_shape = model.input_shape   # e.g., (None, H, W, C) or (None, D, H, W, C)
model_output_shape = model.output_shape
print("Model input shape:", model_input_shape)
print("Model output shape:", model_output_shape)

# Determine whether model is 2D or 3D and expected channels
# Common cases:
#  - 2D: (None, H, W, C)
#  - 3D: (None, D, H, W, C) or (None, H, W, D, C) (rare)
is_3d_model = (len(model_input_shape) == 5)
if is_3d_model:
    # assume (None, D, H, W, C)
    _, in_depth, in_h, in_w, in_ch = model_input_shape
else:
    _, in_h, in_w, in_ch = model_input_shape
    in_depth = None

print(f"is_3d_model={is_3d_model}, in_h={in_h}, in_w={in_w}, in_ch={in_ch}, in_depth={in_depth}")

# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def load_nifti_safe(path):
    """Load NIfTI file with nibabel and return numpy array as float32."""
    img = nib.load(path)
    arr = img.get_fdata()
    return arr.astype(np.float32)

def zscore_normalize(slice_arr):
    """Z-score normalize a 2D slice (avoid division by zero)."""
    mean = np.mean(slice_arr)
    std = np.std(slice_arr) + 1e-8
    norm = (slice_arr - mean) / std
    return norm

def minmax_normalize(slice_arr):
    mn = np.min(slice_arr)
    mx = np.max(slice_arr)
    if mx - mn < 1e-8:
        return slice_arr - mn
    return (slice_arr - mn) / (mx - mn)

def find_modalities_from_files(filepaths):
    """Given saved uploaded file paths, return dictionary with modality -> path.
       Looks for 'flair', 't1ce', 't1', 't2' in filenames (case-insensitive)."""
    modalities = {}
    for p in filepaths:
        name = os.path.basename(p).lower()
        if 'flair' in name and 'flair' not in modalities:
            modalities['flair'] = p
        elif 't1ce' in name and 't1ce' not in modalities:
            modalities['t1ce'] = p
        elif ('t1' in name and 't1ce' not in name) and 't1' not in modalities:
            modalities['t1'] = p
        elif 't2' in name and 't2' not in modalities:
            modalities['t2'] = p
        elif 'seg' in name and 'seg' not in modalities:
            modalities['seg'] = p
    return modalities

def build_input_for_slice(modalities_data, slice_idx, expected_channels):
    """Build input array for a single slice according to expected_channels.
       modalities_data is dict of modality -> 3D numpy arrays."""
    # Preferred ordering for channels: ['flair','t1','t1ce','t2']
    order_4 = ['flair', 't1', 't1ce', 't2']
    order_2 = ['flair', 't1ce']

    channels = []
    if expected_channels >= 4:
        order = order_4
    elif expected_channels == 2:
        order = order_2
    elif expected_channels == 1:
        # fallback use flair
        order = ['flair']
    else:
        # any other, attempt to use as many as available
        order = order_4[:expected_channels]

    for m in order:
        if m in modalities_data:
            vol = modalities_data[m]
            if slice_idx < 0 or slice_idx >= vol.shape[2]:
                raise IndexError("slice_idx out of range")
            sl = vol[:, :, slice_idx]
            sl = zscore_normalize(sl)
            channels.append(sl)
        else:
            # If modality missing, append zeros
            if len(channels) == 0:
                shape0 = next(iter(modalities_data.values())).shape
                channels.append(np.zeros((shape0[0], shape0[1]), dtype=np.float32))
            else:
                channels.append(np.zeros_like(channels[0]))
    # stack into HxWxC
    stacked = np.stack(channels, axis=-1)
    return stacked

def prepare_volume_for_3d_model(modalities_data, expected_depth, expected_h, expected_w, expected_ch):
    """Resample/resize volumes to expected 3D shape and return array shaped (D,H,W,C)."""
    # Use order of modalities: flair,t1,t1ce,t2
    order = ['flair', 't1', 't1ce', 't2']
    avail = [m for m in order if m in modalities_data]
    if len(avail) == 0:
        raise ValueError("No modalities found for 3D model.")
    # create array D x H x W x C
    # We'll resize each modality volume to (expected_h, expected_w, expected_depth)
    # Note: resizing 3D properly should use interpolation; here we do slice-by-slice resize for simplicity.
    vols = []
    for m in avail[:expected_ch]:
        v = modalities_data[m]  # shape (H0,W0,D0)
        # transpose to (D0,H0,W0)
        v_dhw = np.transpose(v, (2,0,1))
        # resize each slice to expected_h x expected_w
        resized_slices = []
        for sl in v_dhw:
            sl_norm = zscore_normalize(sl)
            sl_res = cv2.resize(sl_norm, (expected_w, expected_h), interpolation=cv2.INTER_LINEAR)
            resized_slices.append(sl_res)
        # now have list of expected_h x expected_w of length D0; we need to resample depth to expected_depth
        vol_res = np.stack(resized_slices, axis=0).astype(np.float32)  # shape D0 x H x W
        # resample depth dimension using linear interpolation along axis 0
        if vol_res.shape[0] != expected_depth:
            # simple linear interpolation along axis 0
            old_idx = np.linspace(0, 1, vol_res.shape[0])
            new_idx = np.linspace(0, 1, expected_depth)
            vol_interp = np.zeros((expected_depth, expected_h, expected_w), dtype=np.float32)
            for hh in range(expected_h):
                for ww in range(expected_w):
                    vol_interp[:, hh, ww] = np.interp(new_idx, old_idx, vol_res[:, hh, ww])
            vol_res = vol_interp
        # transpose to H x W x D
        vol_res = np.transpose(vol_res, (1,2,0))  # H x W x D
        vols.append(vol_res)
    # stack channels -> H x W x D x C
    hwdc = np.stack(vols, axis=-1)
    return hwdc  # shape H x W x D x C

# -----------------------------------------------------------------------------
# Main prediction function that adapts to model shape
# -----------------------------------------------------------------------------
def predict_and_save_visuals(modalities_paths):
    """
    modalities_paths: dict with modality name -> path
    Saves original.png, mask.png, overlay.png to static/results
    Returns: tumor_present (bool), tumor_percentage (float)
    """
    # Load modality volumes
    modalities_data = {}
    for m, p in modalities_paths.items():
        modalities_data[m] = load_nifti_safe(p)

    H0, W0, D0 = next(iter(modalities_data.values())).shape
    # Decide slice index = middle
    slice_idx = D0 // 2

    if is_3d_model:
        # Prepare 3D input
        expected_d = int(in_depth) if in_depth is not None else D0
        expected_h = int(in_h)
        expected_w = int(in_w)
        expected_ch = int(in_ch)
        vol = prepare_volume_for_3d_model(modalities_data, expected_d, expected_h, expected_w, expected_ch)
        # model expects (1, D, H, W, C) or (1, H, W, D, C) - we'll try (1, D, H, W, C)
        try:
            inp = np.expand_dims(np.transpose(vol, (2,0,1,3)), axis=0)  # (1, D, H, W, C)
            preds = model.predict(inp, verbose=0)
            # preds expected shape (1, D, H, W, n_classes) or (1, D, H, W)
            pred_volume = preds[0]
            # If last dim >1, take argmax; else threshold
            if pred_volume.ndim == 4 and pred_volume.shape[-1] > 1:
                pred_mask_volume = np.argmax(pred_volume, axis=-1).astype(np.uint8)
            else:
                # shape (D,H,W) maybe; ensure threshold
                if pred_volume.ndim == 3:
                    pred_mask_volume = (pred_volume > 0.5).astype(np.uint8)
                elif pred_volume.ndim == 4 and pred_volume.shape[-1] == 1:
                    pred_mask_volume = (pred_volume[..., 0] > 0.5).astype(np.uint8)
                else:
                    raise ValueError("Unhandled prediction shape for 3D model: " + str(pred_volume.shape))
        except Exception as e:
            raise RuntimeError("3D model prediction failed: " + str(e))
    else:
        # 2D model: predict per-slice
        expected_h = int(in_h)
        expected_w = int(in_w)
        expected_ch = int(in_ch)
        pred_mask_volume = np.zeros((H0, W0, D0), dtype=np.uint8)
        for i in range(D0):
            inp_slice = build_input_for_slice(modalities_data, i, expected_ch)  # H0 x W0 x C
            inp_resized = cv2.resize(inp_slice, (expected_w, expected_h), interpolation=cv2.INTER_LINEAR)
            # ensure shape (1,H,W,C)
            inp_resized = np.expand_dims(inp_resized, axis=0).astype(np.float32)
            preds = model.predict(inp_resized, verbose=0)
            # interpret prediction
            if preds.ndim == 4:  # (1,H,W,classes)
                pred = preds[0]
                if pred.shape[-1] > 1:
                    pred_class = np.argmax(pred, axis=-1).astype(np.uint8)
                else:
                    pred_class = (pred[..., 0] > 0.5).astype(np.uint8)
            elif preds.ndim == 3:  # (1,H,W) maybe
                pred_class = (preds[0] > 0.5).astype(np.uint8)
            else:
                raise ValueError("Unhandled prediction shape for 2D model: " + str(preds.shape))

            # resize back to original (H0,W0)
            pred_back = cv2.resize(pred_class.astype(np.uint8), (W0, H0), interpolation=cv2.INTER_NEAREST)
            pred_mask_volume[:, :, i] = pred_back

    # tumor detection
    tumor_present = np.any(pred_mask_volume > 0)
    tumor_percentage = float(np.sum(pred_mask_volume) * 100.0 / np.prod(pred_mask_volume.shape))

    # Save visuals for slice_idx (original, mask, overlay)
    flair_vol = None
    if 'flair' in modalities_data:
        flair_vol = modalities_data['flair']
    else:
        flair_vol = next(iter(modalities_data.values()))

    original_slice = flair_vol[:, :, slice_idx]
    # normalize original to 0-255
    orig_255 = cv2.normalize(original_slice, None, 0, 255, cv2.NORM_MINMAX)
    orig_uint8 = orig_255.astype(np.uint8)
    orig_rgb = cv2.cvtColor(orig_uint8, cv2.COLOR_GRAY2BGR)

    mask_slice = pred_mask_volume[:, :, slice_idx].astype(np.uint8)
    mask_uint8 = (mask_slice * 255).astype(np.uint8)
    mask_color = cv2.applyColorMap(mask_uint8, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(orig_rgb, 0.7, mask_color, 0.3, 0)

    cv2.imwrite(os.path.join(app.config['RESULT_FOLDER'], 'original.png'), orig_rgb)
    cv2.imwrite(os.path.join(app.config['RESULT_FOLDER'], 'mask.png'), mask_uint8)
    cv2.imwrite(os.path.join(app.config['RESULT_FOLDER'], 'overlay.png'), overlay)

    return tumor_present, round(tumor_percentage, 4)

# -----------------------------------------------------------------------------
# Flask routes
# -----------------------------------------------------------------------------
@app.route("/", methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        files = request.files.getlist('files')
        if not files:
            return render_template('index.html', result_image=False, error="No files uploaded.")

        # create unique upload folder per request
        upload_id = secure_filename(files[0].filename).rsplit('.', 1)[0]
        upload_folder = os.path.join(app.config['UPLOAD_FOLDER'], upload_id)
        if os.path.exists(upload_folder):
            shutil.rmtree(upload_folder)
        os.makedirs(upload_folder, exist_ok=True)

        saved_paths = []
        for f in files:
            filename = secure_filename(f.filename)
            fp = os.path.join(upload_folder, filename)
            f.save(fp)
            saved_paths.append(fp)

        # identify modalities
        modalities = find_modalities_from_files(saved_paths)
        # require at least flair and t1ce ideally
        if 'flair' not in modalities or ('t1ce' not in modalities and 't1' not in modalities):
            return render_template('index.html', result_image=False,
                                   error="Please upload at least FLAIR and T1CE/T1 files (filenames must include modality name).")

        # run prediction
        try:
            tumor_present, tumor_pct = predict_and_save_visuals(modalities)
        except Exception as e:
            return render_template('index.html', result_image=False, error=f"Prediction failed: {str(e)}")

        return render_template('index.html', result_image=True, tumor_present=tumor_present, tumor_percentage=tumor_pct)

    return render_template('index.html', result_image=False)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
