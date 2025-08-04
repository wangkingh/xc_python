import sys
import os

# 保证能找到 lib/ 里的 xc_cuda.so
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'lib'))
import xc_cuda

# ====== 固定参数 ======
SRC_LIST = "VV.AAKH.U.txt"
STA_LIST = "VV.ABNH.U.txt"
NCF_DIR  = "output"
CC_LEN   = 500
GROUP_SIZE = 7
CPU_COUNT = 20
GPU_ID = 0

def main():
    # 步骤1：加载
    try:
        handle = xc_cuda.loader(
            SRC_LIST,
            STA_LIST,
            NCF_DIR,
            CC_LEN,
            GROUP_SIZE,
            CPU_COUNT
        )
    except Exception as e:
        print("loader_run failed:", e)
        sys.exit(1)

    # 步骤2：计算
    try:
        ret = xc_cuda.computer(handle, GPU_ID)
        print("computer_run 返回值:", ret)
    except Exception as e:
        print("computer_run failed:", e)
        ret = -1

    # 步骤3：释放
    xc_cuda.loader_free_run(handle)

    sys.exit(ret)

if __name__ == "__main__":
    main()
