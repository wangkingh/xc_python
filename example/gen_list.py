import os
import re
from collections import defaultdict

# 设置要遍历的根目录
root_dir = '/mnt/d/test_fastxc_output/segspec'
output_dir = './'
os.makedirs(output_dir, exist_ok=True)

# 正则提取 台网 台站 日期 分量
pattern = re.compile(r'([A-Z0-9]+)\.([A-Z0-9]+)\.(\d{4}\.\d{3}\.\d{4})\.([A-Z])\.segspec$')

# 字典存储，每个台网-台站-分量 对应一个文件列表
sta_dict = defaultdict(list)

# 遍历目录
for dirpath, _, filenames in os.walk(root_dir):
    for filename in filenames:
        match = pattern.match(filename)
        if match:
            net, sta, date, comp = match.groups()
            key = f"{net}.{sta}.{comp}"
            full_path = os.path.join(dirpath, filename)
            # 用日期部分排序
            sta_dict[key].append((date, full_path))

# 输出到txt
for key, items in sta_dict.items():
    # 按日期排序
    items_sorted = sorted(items, key=lambda x: x[0])
    # 只写绝对路径
    out_file = os.path.join(output_dir, f"{key}.txt")
    with open(out_file, 'w') as f:
        for date, path in items_sorted:
            f.write(f"{path}\n")

print("Done!")
