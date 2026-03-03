import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pdb
import os
import pandas as pd
from utils.utils import *
from PIL import Image
from math import floor
import matplotlib.pyplot as plt
from dataset_modules.wsi_dataset import Wsi_Region, Wsi_Region_v2
from utils.transform_utils import get_eval_transforms
import h5py
from wsi_core.WholeSlideImage import WholeSlideImage
from scipy.stats import percentileofscore
import math
from utils.file_utils import save_hdf5
from scipy.stats import percentileofscore
from utils.constants import MODEL2CONSTANTS
from tqdm import tqdm
from PatchGenerate import PatchGenerator
from mpAI.common import *
from wsi_core.wsi_utils import save_hdf5, screen_coords, to_percentiles
import cv2

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

class MpImageHeatmap:
    """
    用于从MpImage生成热力图的类
    """
    def __init__(self, mpimg, scale, region_size):
        """
        Args:
            mpimg: MpImage对象
            scale: 缩放系数 (imgmpp/workmpp)
            region_size: 区域大小 (width, height)
        """
        self.mpimg = mpimg
        self.scale = scale
        self.region_size = region_size
    
    def visHeatmap(self, scores, coords,
                patch_size=(256, 256),
                blank_canvas=False,
                canvas_color=(255, 255, 255),
                alpha=0.4,
                blur=False,
                overlap=0.0,
                convert_to_percentiles=False,
                binarize=False,
                thresh=0.5,
                max_size=None,
                custom_downsample=1,
                cmap='coolwarm',
                top_left=(0, 0),
                bot_right=None,
                max_side=8000):
        """
        Memory-safe heatmap drawing that uses self.mpimg.read(scale) as canvas.
        - coords, patch_size are in level0 coordinates.
        - self.scale is the scalar mapping from level0 -> canvas pixels (img_pixel = level0_pixel * self.scale).
        - max_side: maximum allowed max(width, height) of canvas in pixels; if exceeded, we downscale further automatically.
        """

        # flatten if needed
        if len(getattr(scores, "shape", ())) == 2:
            scores = scores.flatten()

        # binarize threshold
        if binarize:
            threshold = (1.0 / len(scores)) if thresh < 0 else thresh
        else:
            threshold = 0.0

        # normalize scores robustly
        scores = np.asarray(scores, dtype=np.float32)
        if convert_to_percentiles:
            scores = to_percentiles(scores).astype(np.float32) / 100.0
        else:
            # if values appear to be in 0..100, normalize to 0..1; else assume already in 0..1
            if scores.max() > 1.0:
                scores = scores / float(scores.max())

        # normalize patch_size tuple
        if np.isscalar(patch_size):
            patch_size = (int(patch_size), int(patch_size))
        else:
            patch_size = tuple(int(x) for x in patch_size[:2])

        # prepare scale (force scalar -> array of 2)
        if np.isscalar(self.scale):
            scale_array = np.array([self.scale, self.scale], dtype=np.float32)
        else:
            scale_array = np.array(self.scale).flatten().astype(np.float32)
            if scale_array.size == 1:
                scale_array = np.array([scale_array[0], scale_array[0]], dtype=np.float32)
            else:
                scale_array = scale_array[:2]

        # compute original region size in level0 -> by class constructor region_size is (w,h) in level0
        w0, h0 = self.region_size

        if bot_right is None:
            bot_right = (w0, h0)

        # Crop coords to requested bbox (in level0); if user passed top_left/bot_right in level0 coords:
        coords = np.asarray(coords, dtype=np.int64)
        if top_left is not None and bot_right is not None:
            # simple screen: keep coords whose top-left inside bbox
            tl = np.asarray(top_left, dtype=np.int64)
            br = np.asarray(bot_right, dtype=np.int64)
            mask = (coords[:, 0] >= tl[0]) & (coords[:, 1] >= tl[1]) & (coords[:, 0] < br[0]) & (coords[:, 1] < br[1])
            coords = coords[mask]
            scores = scores[mask]
            # shift to bbox origin (still level0)
            coords = coords - tl
            w0 = int(br[0] - tl[0]); h0 = int(br[1] - tl[1])

        # compute canvas size after applying given scale
        # scale maps level0 -> canvas pixels: canvas_pixel = level0_pixel * scale
        canvas_w = int(math.ceil(w0 * scale_array[0]))
        canvas_h = int(math.ceil(h0 * scale_array[1]))

        # if canvas too large, reduce scale further to cap max_side (to avoid OOM)
        max_dim = max(canvas_w, canvas_h)
        down_factor = max(1, int(math.ceil(float(max_dim) / float(max_side))))  # integer >=1
        final_scale = scale_array / float(down_factor)

        canvas_w = int(math.ceil(w0 * final_scale[0]))
        canvas_h = int(math.ceil(h0 * final_scale[1]))

        print(f"\ncreating heatmap for (level0 region) w0={w0}, h0={h0}")
        print(f"using final_scale={final_scale} -> canvas (w,h)=({canvas_w},{canvas_h}), down_factor={down_factor}")
        print("scaled patch size (approx):", (int(math.ceil(patch_size[0] * final_scale[0])), int(math.ceil(patch_size[1] * final_scale[1]))))

        # convert coords and patch_size to canvas pixel coordinates (integer)
        coords_vis = np.ceil(coords.astype(np.float32) * final_scale).astype(np.int64)
        patch_w = int(math.ceil(patch_size[0] * final_scale[0]))
        patch_h = int(math.ceil(patch_size[1] * final_scale[1]))

        # create overlay & counter with memory-safe dtypes
        overlay = np.zeros((canvas_h, canvas_w), dtype=np.float32)
        counter = np.zeros((canvas_h, canvas_w), dtype=np.uint32)

        # accumulate (with clipping to canvas)
        for i, (cx, cy) in enumerate(coords_vis):
            sc = float(scores[i])
            if sc < threshold:
                if binarize:
                    sc = 0.0
                else:
                    sc = 0.0  # below threshold treated as zero; keep same semantics as you had
            else:
                if binarize:
                    sc = 1.0

            x1 = int(cx)
            y1 = int(cy)
            x2 = x1 + patch_w
            y2 = y1 + patch_h

            # clip to canvas bounds
            if x1 >= canvas_w or y1 >= canvas_h:
                continue
            if x2 <= 0 or y2 <= 0:
                continue

            x2_c = min(canvas_w, x2)
            y2_c = min(canvas_h, y2)
            x1_c = max(0, x1)
            y1_c = max(0, y1)

            # if patch partially out of bounds, we still add the scalar score to existing pixels
            overlay[y1_c:y2_c, x1_c:x2_c] += sc
            counter[y1_c:y2_c, x1_c:x2_c] += 1

        # average where counter>0
        nonzero = counter > 0
        if np.any(nonzero):
            overlay[nonzero] = overlay[nonzero] / counter[nonzero].astype(np.float32)
        # else overlay stays zeros

        del counter  # free memory

        # optional blur on overlay (small canvas ok)
        if blur:
            k = int(max(1, round(np.mean([patch_w, patch_h]) * (1.0 - overlap))))
            k = max(1, k // 2) * 2 + 1  # make odd >=3
            overlay = cv2.GaussianBlur(overlay, (k, k), 0)

        # prepare canvas image: use mpimg.read(scale=final_scale_scalar)
        # we expect mpimg.read(scale) returns BGR numpy image; adapt if RGB
        final_scale_scalar = float(final_scale[0])  # assumes isotropic
        if not blank_canvas:
            # mpimg.read expects a scalar scale mapping level0->canvas pixel (we assume this)
            bgr = self.mpimg.read(final_scale_scalar)
            if bgr is None:
                raise RuntimeError("mpimg.read returned None - check mpimg API and scale argument")
            # convert to RGB
            img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            img = np.full((canvas_h, canvas_w, 3), canvas_color, dtype=np.uint8)

        # ensure img size matches overlay (some readers may return slightly different size)
        if img.shape[1] != canvas_w or img.shape[0] != canvas_h:
            img = cv2.resize(img, (canvas_w, canvas_h), interpolation=cv2.INTER_LINEAR)

        # prepare colormap
        cmap_fn = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap

        # paint patches onto img with per-patch alpha blending (safe, no full replacement)
        n_total = len(coords_vis)
        report_step = max(1, n_total // 5)
        for i, (cx, cy) in enumerate(coords_vis):
            if (i + 1) % report_step == 0:
                print(f"progress: {i+1}/{n_total}")
            sc = float(scores[i])
            if sc < threshold:
                continue
            x1 = int(cx); y1 = int(cy)
            x2 = x1 + patch_w; y2 = y1 + patch_h
            if x1 >= canvas_w or y1 >= canvas_h:
                continue
            # clip slices
            x1_c = max(0, x1); y1_c = max(0, y1)
            x2_c = min(canvas_w, x2); y2_c = min(canvas_h, y2)
            if x2_c <= x1_c or y2_c <= y1_c:
                continue

            raw_block = overlay[y1_c:y2_c, x1_c:x2_c]
            # normalize raw_block to 0..1 safely
            raw_norm = np.clip(raw_block.astype(np.float32), 0.0, 1.0)

            # map to color
            color_block = (cmap_fn(raw_norm)[:, :, :3] * 255.0).astype(np.uint8)

            # fetch image block and blend
            img_block = img[y1_c:y2_c, x1_c:x2_c]
            # use a per-patch alpha scaled by global alpha and by mean intensity (optional)
            local_alpha = float(alpha)
            # blend: result = (1-a) * img + a * color
            blended = (img_block.astype(np.float32) * (1.0 - local_alpha) + color_block.astype(np.float32) * local_alpha).astype(np.uint8)
            img[y1_c:y2_c, x1_c:x2_c] = blended

        # final optional blur on full image (cheap if canvas small)
        if blur:
            k = int(max(1, round(np.mean([patch_w, patch_h]) * (1.0 - overlap))))
            k = max(1, k // 2) * 2 + 1
            img = cv2.GaussianBlur(img, (k, k), 0)

        # convert to PIL Image and maybe downsample for output
        out_img = Image.fromarray(img)
        ow, oh = out_img.size

        if custom_downsample > 1:
            out_img = out_img.resize((int(ow / custom_downsample), int(oh / custom_downsample)), Image.LANCZOS)
            ow, oh = out_img.size

        if max_size is not None and (ow > max_size or oh > max_size):
            resizeFactor = float(max_size) / float(ow) if ow > oh else float(max_size) / float(oh)
            out_img = out_img.resize((int(ow * resizeFactor), int(oh * resizeFactor)), Image.LANCZOS)

        return out_img

    def _block_blending(self, img, top_left, bot_right, alpha=0.5, blank_canvas=False, block_size=1024):
        """
        块混合：将热力图与原图混合
        
        Args:
            img: 图像数组
            top_left: 左上角坐标
            bot_right: 右下角坐标
            alpha: 混合系数
            blank_canvas: 是否使用空白画布
            block_size: 块大小
        """
        print('\ncomputing blend')
        downsample = [1, 1]
        w = img.shape[1]
        h = img.shape[0]
        block_size_x = min(block_size, w)
        block_size_y = min(block_size, h)
        print('using block size: {} x {}'.format(block_size_x, block_size_y))

        shift = top_left  # amount shifted w.r.t. (0,0)
        for x_start in range(top_left[0], bot_right[0], block_size_x * int(downsample[0])):
            for y_start in range(top_left[1], bot_right[1], block_size_y * int(downsample[1])):
                # 1. convert wsi coordinates to image coordinates via shift and scale
                x_start_img = int((x_start - shift[0]) / int(downsample[0]))
                y_start_img = int((y_start - shift[1]) / int(downsample[1]))
                
                # 2. compute end points of blend tile, careful not to go over the edge of the image
                y_end_img = min(h, y_start_img+block_size_y)
                x_end_img = min(w, x_start_img+block_size_x)

                if y_end_img == y_start_img or x_end_img == x_start_img:
                    continue
                
                # 3. fetch blend block and size
                blend_block = img[y_start_img:y_end_img, x_start_img:x_end_img] 
                blend_block_size = (x_end_img-x_start_img, y_end_img-y_start_img)
                
                if not blank_canvas:
                    # 4. read actual wsi block as canvas block using MpImage
                    ltrb = (x_start, y_start, x_start + blend_block_size[0], y_start + blend_block_size[1])
                    bgr = self.mpimg.read_rect(ltrb, scale=self.scale)
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    canvas = np.array(rgb)
                    # 确保canvas和blend_block大小一致
                    if canvas.shape[:2] != blend_block.shape[:2]:
                        canvas = cv2.resize(canvas, (blend_block_size[0], blend_block_size[1]))
                else:
                    # 4. OR create blank canvas block
                    canvas = np.array(Image.new(size=blend_block_size, mode="RGB", color=(255,255,255)))

                # 5. blend color block and canvas block
                # 确保两个数组大小和通道数一致
                if blend_block.shape != canvas.shape:
                    canvas = cv2.resize(canvas, (blend_block.shape[1], blend_block.shape[0]))
                img[y_start_img:y_end_img, x_start_img:x_end_img] = cv2.addWeighted(
                    blend_block, alpha, canvas, 1 - alpha, 0)
        return img


# 保持向后兼容的函数接口
def visHeatmap(mpimg, scores, coords, scale, region_size, 
                patch_size=(256, 256), 
                blank_canvas=False, canvas_color=(220, 20, 50), alpha=0.4, 
                blur=False, overlap=0.0, 
                convert_to_percentiles=False, 
                binarize=False, thresh=0.5,
                max_size=None,
                custom_downsample=1,
                cmap='coolwarm',
                top_left=(0, 0),
                bot_right=None):
    """
    向后兼容的函数接口
    """
    heatmap_gen = MpImageHeatmap(mpimg, scale, region_size)
    return heatmap_gen.visHeatmap(
        scores, coords, patch_size=patch_size, blank_canvas=blank_canvas,
        alpha=alpha, blur=blur, overlap=overlap, convert_to_percentiles=convert_to_percentiles,
        binarize=binarize, thresh=thresh, max_size=max_size, custom_downsample=custom_downsample,
        cmap=cmap, top_left=top_left, bot_right=bot_right
    )

def score2percentile(score, ref):
    percentile = percentileofscore(ref, score)
    return percentile

def drawHeatmap(scores, coords, slide_path=None, wsi_object=None, vis_level = -1, **kwargs):
    if wsi_object is None:
        wsi_object = WholeSlideImage(slide_path)
        print(wsi_object.name)
    
    wsi = wsi_object.getOpenSlide()
    if vis_level < 0:
        vis_level = wsi.get_best_level_for_downsample(32)
    
    heatmap = wsi_object.visHeatmap(scores=scores, coords=coords, vis_level=vis_level, **kwargs)
    return heatmap

def drawHeatmap_v2(scores, coords, slide_path, work_mpp, **kwargs):
    mpimg = MpImage(slide_path)
    scale = mpimg.mpp/work_mpp
    shape = mpimg.shape
    region_size = (shape[1], shape[0])
    heatmap = visHeatmap(mpimg, scores, coords, scale, region_size, **kwargs)
    mpimg.close()
    return heatmap

def initialize_wsi(wsi_path, seg_mask_path=None, seg_params=None, filter_params=None):
    wsi_object = WholeSlideImage(wsi_path)
    if seg_params['seg_level'] < 0:
        best_level = wsi_object.wsi.get_best_level_for_downsample(32)
        seg_params['seg_level'] = best_level

    wsi_object.segmentTissue(**seg_params, filter_params=filter_params)
    wsi_object.saveSegmentation(seg_mask_path)
    return wsi_object

def initialize_wsi_v2(wsi_path,name, patch_size, step_size, model_seg):
    '''
        wsi核心区域每个patch左上角坐标
    '''
    Image = MpImage(wsi_path)
    Annotation = [{'ancestor_alg': '__wholeimage__'}]
    Param = {}
    oup = model_seg.infer(Image, Annotation, Param)  
    pg = PatchGenerator(wsi_path, name)
    coords = pg.process_contours(oup, patch_size=patch_size, step_size=step_size, min_area=16)
    return coords
    

def compute_from_patches(wsi_object, img_transforms, feature_extractor=None, clam_pred=None, model=None, batch_size=512,  
    attn_save_path=None, ref_scores=None, feat_save_path=None, **wsi_kwargs):    
    top_left = wsi_kwargs['top_left']
    bot_right = wsi_kwargs['bot_right']
    patch_size = wsi_kwargs['patch_size'] 
    
    roi_dataset = Wsi_Region(wsi_object, t=img_transforms, **wsi_kwargs)
    roi_loader = get_simple_loader(roi_dataset, batch_size=batch_size, num_workers=8)
    print('total number of patches to process: ', len(roi_dataset))
    num_batches = len(roi_loader)
    print('number of batches: ', num_batches)
    mode = "w"
    for idx, (roi, coords) in enumerate(tqdm(roi_loader)):
        roi = roi.to(device)
        coords = coords.numpy()
        
        with torch.inference_mode():
            features = feature_extractor(roi)

            if attn_save_path is not None:
                A = model(features, attention_only=True)
           
                if A.size(0) > 1: #CLAM multi-branch attention
                    A = A[clam_pred]

                A = A.view(-1, 1).cpu().numpy()

                if ref_scores is not None:
                    # Ensure ref_scores is 1D array
                    ref_scores = np.array(ref_scores).flatten()
                    # Convert A to 1D for easier indexing
                    A_flat = A.flatten()
                    for score_idx in range(len(A_flat)):
                        score_val = float(A_flat[score_idx])
                        percentile_val = score2percentile(score_val, ref_scores)
                        A_flat[score_idx] = float(percentile_val)
                    # Reshape back to (N, 1)
                    A = A_flat.reshape(-1, 1)

                asset_dict = {'attention_scores': A, 'coords': coords}
                save_path = save_hdf5(attn_save_path, asset_dict, mode=mode)
    
        if feat_save_path is not None:
            asset_dict = {'features': features.cpu().numpy(), 'coords': coords}
            save_hdf5(feat_save_path, asset_dict, mode=mode)

        mode = "a"
    return attn_save_path, feat_save_path, wsi_object


def compute_from_patches_v2(slide_path, coords, work_mpp, img_transforms, feature_extractor=None, clam_pred=None, model=None, batch_size=256,  
    attn_save_path=None, ref_scores=None, feat_save_path=None, **wsi_kwargs):    
    mpimg = MpImage(slide_path)
    scale = mpimg.mpp/work_mpp
    roi_dataset = Wsi_Region_v2(mpimg, coords, scale, t=img_transforms)
    roi_loader = get_simple_loader(roi_dataset, batch_size=batch_size, num_workers=4)
    print('total number of patches to process: ', len(roi_dataset))
    num_batches = len(roi_loader)
    print('number of batches: ', num_batches)
    
    # 收集所有features和coords
    features_list = []
    coords_list = []
    mode = "w"
    
    for idx, (roi, coords_batch) in enumerate(tqdm(roi_loader)):
        roi = roi.to(device)
        coords_batch = coords_batch.numpy()
        
        with torch.inference_mode():
            features = feature_extractor(roi)

            if attn_save_path is not None:
                A = model(features, attention_only=True)
           
                if A.size(0) > 1: #CLAM multi-branch attention
                    A = A[clam_pred]

                A = A.view(-1, 1).cpu().numpy()

                if ref_scores is not None:
                    # Ensure ref_scores is 1D array
                    ref_scores = np.array(ref_scores).flatten()
                    # Convert A to 1D for easier indexing
                    A_flat = A.flatten()
                    for score_idx in range(len(A_flat)):
                        score_val = float(A_flat[score_idx])
                        percentile_val = score2percentile(score_val, ref_scores)
                        A_flat[score_idx] = float(percentile_val)
                    # Reshape back to (N, 1)
                    A = A_flat.reshape(-1, 1)

                asset_dict = {'attention_scores': A, 'coords': coords_batch}
                save_path = save_hdf5(attn_save_path, asset_dict, mode=mode)
    
        # 收集features和coords（无论是否保存文件）
        features_list.append(features.cpu().numpy())
        coords_list.append(coords_batch)
        
        # 如果需要保存文件，保存
        if feat_save_path is not None:
            asset_dict = {'features': features.cpu().numpy(), 'coords': coords_batch}
            save_hdf5(feat_save_path, asset_dict, mode=mode)
            mode = "a"
    
    # 合并所有features和coords
    all_features = np.concatenate(features_list, axis=0)
    all_coords = np.concatenate(coords_list, axis=0)
    
    mpimg.close()
    return attn_save_path, feat_save_path, all_features, all_coords

def compute_from_patches_v3(feat_file_path, coords=None):
    """
    从已保存的特征文件（.pt或.h5）加载特征
    
    Args:
        feat_file_path: 特征文件路径（.pt或.h5）
        coords: 坐标数组 (n_patches x 2)，可选。如果为None且文件是h5格式，将从h5文件中读取coords
    
    Returns:
        features: 特征数组 (numpy array)
        coords: 坐标数组 (numpy array)
    """
    print('Loading features from: {}'.format(feat_file_path))
    
    # 从文件加载特征，根据实际文件格式判断
    features = None
    
    # 首先尝试根据扩展名判断
    if feat_file_path.endswith('.pt'):
        try:
            features = torch.load(feat_file_path, map_location='cpu')
            if isinstance(features, torch.Tensor):
                features = features.numpy()
            print('Successfully loaded from .pt file')
            # pt文件不包含coords，必须从外部传入
            if coords is None:
                raise ValueError('pt file does not contain coords, coords parameter must be provided')
        except Exception as e:
            if isinstance(e, ValueError) and 'coords' in str(e):
                raise e
            print('Warning: Failed to load as .pt file: {}'.format(e))
            print('Trying to load as .h5 file instead...')
            # 如果.pt加载失败，尝试作为.h5加载
            try:
                with h5py.File(feat_file_path, 'r') as f:
                    features = f['features'][:]
                    # h5文件可能包含coords
                    if 'coords' in f:
                        coords_from_file = f['coords'][:]
                        print('Found coords in h5 file, using coords from file')
                        coords = coords_from_file
            except Exception as e2:
                raise ValueError('Failed to load file as both .pt and .h5 format. .pt error: {}, .h5 error: {}'.format(e, e2))
    
    elif feat_file_path.endswith('.h5'):
        try:
            with h5py.File(feat_file_path, 'r') as f:
                features = f['features'][:]
                # h5文件必须包含coords，优先使用文件中的coords
                if 'coords' in f:
                    coords_from_file = f['coords'][:]
                    print('Found coords in h5 file, using coords from file')
                    coords = coords_from_file
                elif coords is None:
                    raise ValueError('h5 file does not contain coords and coords parameter is None')
            print('Successfully loaded from .h5 file')
        except Exception as e:
            if isinstance(e, ValueError) and 'coords' in str(e):
                raise e
            print('Warning: Failed to load as .h5 file: {}'.format(e))
            print('Trying to load as .pt file instead...')
            # 如果.h5加载失败，尝试作为.pt加载
            try:
                features = torch.load(feat_file_path, map_location='cpu')
                if isinstance(features, torch.Tensor):
                    features = features.numpy()
                print('Successfully loaded from .pt file')
                if coords is None:
                    raise ValueError('pt file does not contain coords, coords parameter must be provided')
            except Exception as e2:
                if isinstance(e2, ValueError) and 'coords' in str(e2):
                    raise e2
                raise ValueError('Failed to load file as both .h5 and .pt format. .h5 error: {}, .pt error: {}'.format(e, e2))
    else:
        # 没有扩展名或未知扩展名，尝试两种格式
        print('Unknown file extension, trying both formats...')
        try:
            with h5py.File(feat_file_path, 'r') as f:
                features = f['features'][:]
                # 如果h5文件中有coords，优先使用文件中的coords
                if 'coords' in f:
                    coords_from_file = f['coords'][:]
                    print('Found coords in h5 file, using coords from file')
                    coords = coords_from_file
                elif coords is None:
                    raise ValueError('h5 file does not contain coords and coords parameter is None')
            print('Successfully loaded as .h5 file')
        except:
            try:
                features = torch.load(feat_file_path, map_location='cpu')
                if isinstance(features, torch.Tensor):
                    features = features.numpy()
                print('Successfully loaded as .pt file')
                if coords is None:
                    raise ValueError('pt file does not contain coords, coords parameter must be provided')
            except Exception as e:
                if isinstance(e, ValueError) and 'coords' in str(e):
                    raise e
                raise ValueError('Failed to load file. Tried both .h5 and .pt formats. Error: {}'.format(e))
    
    if features is None:
        raise ValueError('Failed to load features from file: {}'.format(feat_file_path))
    
    if coords is None:
        raise ValueError('coords is None after loading features. Please provide coords or ensure h5 file contains coords.')
    
    print('Loaded features shape: {}'.format(features.shape))
    print('Number of patches: {}'.format(len(coords)))
    
    # 确保coords和features数量一致
    if len(features) != len(coords):
        print('Warning: features length ({}) != coords length ({}), using min length'.format(len(features), len(coords)))
        min_len = min(len(features), len(coords))
        features = features[:min_len]
        coords = coords[:min_len]
    
    print('Returning features shape: {}, coords shape: {}'.format(features.shape, coords.shape))
    
    return features, coords