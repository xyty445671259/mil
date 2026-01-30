import os
import shutil
import pandas as pd

# ================= 配置区 =================
xlsx_path = "/home/xuanyu/文档/嗜酸粒细胞.xlsx"

# 源目录
src_dir_pasm = "/mnt/DATA/北大一/病理大模型扫片数据/第三队列汇总"
src_dir_he   = "/mnt/DATA/北大一/病理大模型扫片数据/第三队列汇总/HE"

# 目标目录
dst_dir = "/home/xuanyu/图片/嗜酸细胞"

# xlsx 中病理号列名
id_col = "病理号"

# ========================================

os.makedirs(dst_dir, exist_ok=True)

# 读取 xlsx
df = pd.read_excel(xlsx_path)

if id_col not in df.columns:
    raise ValueError(f"xlsx 中找不到列：{id_col}")

ids = df[id_col].dropna().astype(str)

def copy_if_exists(filename, src_dir, dst_dir):
    src_path = os.path.join(src_dir, filename)
    dst_path = os.path.join(dst_dir, filename)

    if not os.path.exists(src_path):
        print(f"[NOT FOUND] {src_path}")
        return

    if os.path.exists(dst_path):
        print(f"[SKIP] already exists: {filename}")
        return

    shutil.copy2(src_path, dst_path)
    print(f"[COPIED] {filename}")

for pid in ids:
    pid = pid.strip()
    base = f"K{pid}"

    fname_pasm = f"{base}-PASM+Masson.tif"
    fname_he   = f"{base}-HE.tif"

    copy_if_exists(fname_pasm, src_dir_pasm, dst_dir)
    copy_if_exists(fname_he,   src_dir_he,   dst_dir)

print("Done.")
