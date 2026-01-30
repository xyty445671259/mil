import os
import time
import json
import h5py
import cv2
import numpy as np
import multiprocessing as mp
from tqdm import tqdm
from ForgroundSeg import ModelRunner
from mpAI.common import *
from wsi_core.util_classes import *
from wsi_core.wsi_utils import *
import pickle

class PatchGenerator:
    """
    使用模型推理得到的 oup (regions with 'points') 来生成 patch。
    默认是在level0上采集patch.
    """

    def __init__(self, wsi_path_or_obj, read_region_fn_name='read_rect'):
        """
        wsi_path_or_obj: filepath (str) or a WholeSlideImage-like object.
        read_region_fn_name: name of function to read rectangle from WSI_object.
            default 'read_rect'. If missing, code will try to use openslide read_region.
        """
        self.wsi_path_or_obj = wsi_path_or_obj
        self.wsi_obj = MpImage(self.wsi_path_or_obj)
        self.read_region_fn_name = read_region_fn_name
        self._full_image_cache = None
        self.holes = None
        self.hdf5_file = None
        self.name = os.path.splitext(os.path.basename(wsi_path_or_obj))[0]


    def _normalise_regions(self, oup):
        """
        Prepare regions list from oup. oup是模型推理的输出. 将里面的points转成array,同时保留可能有用的key,比如label.
        Accepts:
          - oup is a list and oup[0] is a list -> regions = oup[0]
          - oup is a list of dicts -> regions = oup
        Each region expected to be dict with 'points' key (list of [x,y]).
        """
        if not isinstance(oup, list):
            raise ValueError("oup must be a list")
        if len(oup) == 0:
            return []
        first = oup[0]
        if isinstance(first, list):
            regions = first
        else:
            regions = oup
        # filter those that have points-like keys
        good = []
        for r in regions:
            if not isinstance(r, dict):
                continue
            pts = None
            for k in ('points', 'contour', 'polygon'):
                if k in r:
                    pts = r[k]
                    break
            if pts is None:
                continue
            pts_arr = np.array(pts, dtype=np.int32)
            if pts_arr.ndim != 2 or pts_arr.shape[1] != 2:
                continue
            good.append({'points': pts_arr, **{kk:v for kk,v in r.items() if kk!='points'}})
        return good

    @staticmethod
    def isInHoles(holes, pt, patch_size):
        for hole in holes:
            if cv2.pointPolygonTest(hole, (pt[0]+patch_size/2, pt[1]+patch_size/2), False) > 0:
                return 1
        
        return 0
    
    @staticmethod
    def isInContours(cont_check_fn, pt, holes=None, patch_size=256):
        """
        先用 contour_fn 判断 patch 是否在前景轮廓内，再用 holes 过滤孔洞里的 patch。
        """
        if cont_check_fn(pt):
            if holes is not None:
                return not PatchGenerator.isInHoles(holes, pt, patch_size)
            else:
                return 1
        return 0

    def compute_holes(self, oup, min_area=10):
        """
        从模型输出 oup 中为每个 region 计算内部的孔洞。
        返回值：(regions, holes_per_region)
        - regions: 正规化后的 region 列表（每项是 dict,含 'points' np.array)
        - holes_per_region: list, len == len(regions).
                每项是该 region 的 hole 列表, hole 为 np.array(shape=(M,2), dtype=int32)
        参数:
        - min_area: 像素面积阈值, 过滤过小的 hole
        """
        regions = self._normalise_regions(oup)
        holes_per_region = []

        for r in regions:
            pts = r['points'].astype(np.int32)
            if pts.ndim != 2 or pts.shape[0] < 3:
                holes_per_region.append([])
                continue

            # bbox in full-image coordinates
            x, y, w, h = r['bbx']

            # 小掩膜（bbox 内），把多边形坐标平移到 bbox 内
            pts_shift = pts - np.array([x, y])
            # ensure w/h >=1
            w_box = max(1, w)
            h_box = max(1, h)
            mask = np.zeros((h_box, w_box), dtype=np.uint8)

            try:
                cv2.fillPoly(mask, [pts_shift.reshape(-1, 1, 2)], 255)
            except Exception:
                # 保底：若 fillPoly 失败，则返回空 hole
                holes_per_region.append([])
                continue

            # 找轮廓与层级（RETR_CCOMP 会给出父子关系）
            conts, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)

            holes = []
            if hierarchy is not None:
                # hierarchy 形状 (n,1,4) 或 (n,4) ，我们把它变成 (n,4)
                hq = np.array(hierarchy).squeeze()
                if hq.ndim == 1:
                    # 极端情况：只有一个輪廓时 squeeze 变成 (4,), 统一转成 (1,4)
                    hq = hq.reshape(1, 4)

                for idx, hinfo in enumerate(hq):
                    parent = int(hinfo[3])  # parent index: -1 表示顶层（外轮廓）
                    if parent != -1:
                        cnt = conts[idx]
                        area = cv2.contourArea(cnt)
                        if area < min_area:
                            continue
                        # 将 hole 坐标从 bbox 坐标系平移回全图坐标系
                        cnt_xy = cnt.reshape(-1, 2) + np.array([x, y])
                        holes.append(cnt_xy.astype(np.int32))

            holes_per_region.append(holes)

        return regions, holes_per_region

    
    def _getPatchGenerator(self, cont, cont_idx, patch_level, save_path, patch_size=256, step_size=256, custom_downsample=1,
            white_black=True, white_thresh=15, black_thresh=50, contour_fn='four_pt', use_padding=True):
            start_x, start_y, w, h = cv2.boundingRect(cont) if cont is not None else (0, 0, self.level_dim[patch_level][0], self.level_dim[patch_level][1])
            print("Bounding Box:", start_x, start_y, w, h)
            print("Contour Area:", cv2.contourArea(cont))
            
            if custom_downsample > 1:
                assert custom_downsample == 2 
                target_patch_size = patch_size
                patch_size = target_patch_size * 2
                step_size = step_size * 2
                print("Custom Downsample: {}, Patching at {} x {}, But Final Patch Size is {} x {}".format(custom_downsample, patch_size, patch_size, 
                    target_patch_size, target_patch_size))

            patch_downsample = (1,1)
            ref_patch_size = (patch_size*patch_downsample[0], patch_size*patch_downsample[1])
            
            step_size_x = step_size * patch_downsample[0]
            step_size_y = step_size * patch_downsample[1]
            
            if isinstance(contour_fn, str):
                if contour_fn == 'four_pt':
                    cont_check_fn = isInContourV3_Easy(contour=cont, patch_size=ref_patch_size[0], center_shift=0.5)
                elif contour_fn == 'four_pt_hard':
                    cont_check_fn = isInContourV3_Hard(contour=cont, patch_size=ref_patch_size[0], center_shift=0.5)
                elif contour_fn == 'center':
                    cont_check_fn = isInContourV2(contour=cont, patch_size=ref_patch_size[0])
                elif contour_fn == 'basic':
                    cont_check_fn = isInContourV1(contour=cont)
                else:
                    raise NotImplementedError
            else:
                assert isinstance(contour_fn, Contour_Checking_fn)
                cont_check_fn = contour_fn

            img_w, img_h = self.wsi_obj.shape[1], self.wsi_obj.shape[0]
            if use_padding:
                stop_y = start_y+h
                stop_x = start_x+w
            else:
                stop_y = min(start_y+h, img_h-ref_patch_size[1])
                stop_x = min(start_x+w, img_w-ref_patch_size[0])

            count = 0
            for y in range(start_y, stop_y, step_size_y):
                for x in range(start_x, stop_x, step_size_x):

                    if not self.isInContours(cont_check_fn, (x,y), self.holes[cont_idx], ref_patch_size[0]): #point not inside contour and its associated holes
                        continue    
                    
                    count+=1
                    patch = self.wsi_obj.read_rect((x,y,x+patch_size, y+patch_size))
                    patch = cv2.cvtColor(patch, cv2.COLOR_RGBA2RGB)
                    if custom_downsample > 1:
                        patch = patch.resize((target_patch_size, target_patch_size))
                    
                    if white_black:
                        if isBlackPatch(np.array(patch), rgbThresh=black_thresh) or isWhitePatch(np.array(patch), satThresh=white_thresh): 
                            continue

                    patch_info = {'x':x // (patch_downsample[0] * custom_downsample), 'y':y // (patch_downsample[1] * custom_downsample), 'cont_idx':cont_idx,
                    'patch':patch, 'name':self.name, 'save_path':save_path}

                    yield patch_info

            
            print("patches extracted: {}".format(count))
            
    def createPatches_bag_hdf5(self, model_oup, save_path, patch_level=0, patch_size=256, step_size=256, save_coord=True, min_area=16,**kwargs):
        # contour_holes = self.holes_tissue
        contours, self.holes = self.compute_holes(model_oup,min_area)
        # print("Creating patches for: ", self.name, "...",)
        start = time.time()
        for idx, dct in enumerate(contours):
            cont = dct['points']
            patch_gen = self._getPatchGenerator(cont, idx, patch_level, save_path, patch_size, step_size, **kwargs)
            
            if self.hdf5_file is None:
                try:
                    first_patch = next(patch_gen)

                # empty contour, continue
                except StopIteration:
                    continue

                file_path = initialize_hdf5_bag(first_patch, save_coord=save_coord)
                self.hdf5_file = file_path

            for patch in patch_gen:
                savePatchIter_bag_hdf5(patch)

        end = time.time() - start
        print(f"create patches time: {end:.1f}s")
        return self.hdf5_file
    def createPatches_bag_pickle(
        self,
        model_oup,
        save_path,
        patch_level=0,
        patch_size=256,
        step_size=256,
        min_area=16,
        **kwargs
    ):
        contours, self.holes = self.compute_holes(model_oup, min_area)

        all_patches = []
        start = time.time()

        for idx, dct in enumerate(contours):
            cont = dct['points']
            patch_gen = self._getPatchGenerator(
                cont,
                idx,
                patch_level,
                save_path,
                patch_size,
                step_size,
                **kwargs
            )

            for patch in patch_gen:
                all_patches.append({
                    'x': patch['x'],
                    'y': patch['y'],
                    'cont_idx': patch['cont_idx'],
                    'patch': patch['patch']
                })
        bag = {
            'name': self.name,
            'patches': all_patches
        }
        os.makedirs(save_path, exist_ok=True)
        pkl_path = os.path.join(save_path, f"{self.name}.pkl")

        with open(pkl_path, 'wb') as f:
            pickle.dump(bag, f, protocol=pickle.HIGHEST_PROTOCOL)

        end = time.time() - start
        print(f"create patches (pickle) time: {end:.1f}s")
        print(f"saved {len(all_patches)} patches to {pkl_path}")

        return pkl_path
model_src = "/home/xuanyu/palgo/core_ins"
wsi_path = "/home/xuanyu/项目/重庆新桥/MIL/vis/svs/1736_HE_S0.svs"
out_h5 = "/home/xuanyu/palgo/multi_instance_learning/mpiMIL/res/"

# 1) run model inference once (you already have this workflow)
with ModelRunner(model_src, version=None, strict_ancestor_alg=False) as runner:
    Image = MpImage(wsi_path)
    Annotation = [{'ancestor_alg': '__wholeimage__'}]
    Param = {}
    start = time.time()
    oup = runner.infer(Image, Annotation, Param)  
    end = time.time() - start
    print(f"infer time: {end:.1f}s")
    Image.close()

# 2) generate patches from oup
pg = PatchGenerator(wsi_path)   # or pass WholeSlideImage instance
file_path = pg.createPatches_bag_pickle(oup, out_h5, patch_size=256, step_size=64, min_area=16)
