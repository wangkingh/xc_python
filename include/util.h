#ifndef _UTIL_H_
#define _UTIL_H_

#include <stdio.h>
#include <stdlib.h>
#include <linux/limits.h>
#include <pthread.h> /* 如果本来就已在别处包含，可省略 */
#include <time.h>    /* struct timespec */
#include "sac.h"

/*---------------- 结构体 ----------------*/
typedef struct
{
  pthread_mutex_t mtx;
  int valid; /* -1: default; 1: ready to file; 2: finish to file */
  char fname[PATH_MAX];
  SACHEAD *phead;
  float *pdata;
} SHAREDITEM;

/*============= 这里开始加 C 链接保护 =============*/
#ifdef __cplusplus
extern "C"
{
#endif

  /*---------------- 函数原型 ----------------*/
  size_t QueryAvailCpuRam(void);
  size_t EstimateCpuBatch(size_t fixedRam, size_t unitRam);

  void CpuMalloc(void **pptr, size_t sz);
  void CpuCalloc(void **pptr, size_t sz);
  void CpuFree(void **pptr);

  double getElapsedTime(struct timespec start, struct timespec end);

#ifdef __cplusplus
} /* extern "C" */
#endif
/*=========== C 链接保护结束 ===========*/

#endif /* _UTIL_H_ */
