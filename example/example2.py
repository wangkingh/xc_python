import sys
import os
import threading
import queue

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'lib'))
import xc_cuda

SRC_LISTS = ["VV.AAKH.U.txt", "VV.ABNH.U.txt"]
STA_LISTS = ["VV.AAKH.U.txt", "VV.ABNH.U.txt"]
NCF_DIR   = "output"
CC_LEN    = 500
GROUP_SIZE = 7
CPU_COUNT = 20
GPU_ID = 0

HANDLE_QUEUE_SIZE = 2  # 双buffer

def loader_worker(src_lists, sta_lists, handle_queue):
    # 全组合
    for src in src_lists:
        for sta in sta_lists:
            try:
                handle = xc_cuda.loader(
                    src, sta, NCF_DIR, CC_LEN, GROUP_SIZE, CPU_COUNT
                )
                print(f"Loader: 加载 {src}-{sta} 完成")
                handle_queue.put((src, sta, handle))  # 放队列，可能阻塞
            except Exception as e:
                print(f"Loader: 加载 {src}-{sta} 失败: {e}")
    # 告知 computer 线程没有任务了
    handle_queue.put(None)

def computer_worker(handle_queue):
    while True:
        item = handle_queue.get()
        if item is None:
            break
        src, sta, handle = item
        try:
            ret = xc_cuda.computer(handle, GPU_ID)
            print(f"Computer: {src}-{sta} 计算完成，返回值: {ret}")
        except Exception as e:
            print(f"Computer: {src}-{sta} 计算失败: {e}")
        xc_cuda.loader_free_run(handle)
        handle_queue.task_done()

def main():
    handle_queue = queue.Queue(maxsize=HANDLE_QUEUE_SIZE)
    loader_thread = threading.Thread(target=loader_worker, args=(SRC_LISTS, STA_LISTS, handle_queue))
    computer_thread = threading.Thread(target=computer_worker, args=(handle_queue,))

    loader_thread.start()
    computer_thread.start()

    loader_thread.join()
    computer_thread.join()
    print("所有任务流水线完成！")

if __name__ == "__main__":
    main()
