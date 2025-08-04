#ifndef GEN_NCF_PATH_H
#define GEN_NCF_PATH_H

#include <stddef.h>   // for size_t
#include <string.h>   // strlen, strcpy, strncpy, strtok, strspn, strcspn, etc.
#include <stdlib.h>   // malloc, free
#include <stdio.h>    // printf, snprintf
#include <math.h>     // floorf
#include <unistd.h>   // access
#include <sys/stat.h> // mkdir
#include <libgen.h>
#include "sac.h"
#include "segspec.h"
#include "cal_dist.h"
#define MAXLINE 1024
#define MAXNAME 256

// 字符串拷贝/分割工具
char *my_strdup(const char *s);
char *my_strtok(char *str, const char *delim, char **saveptr);

// 多级递归目录创建
void CreateDir(char *sPathName);

/**
 * SplitFileName:
 *   按照 "." 分割地震数据文件名，自动提取台网/台站/年/积日/时分/分量
 *   eg: X2.15581.2014.290.0000.BHZ.segspec
 *       => network=X2, station=15581, year=2014, jday=290, hm=0000, channel=BHZ
 */
void SplitFileName(
    const char *fname, const char *delimiter,
    char *network, char *station,
    char *year, char *jday, char *hm, char *channel);

/**
 * SacheadProcess:
 *   自动生成互相关输出用的 SAC 头信息（stla/stlo/evla/evlo/az/baz/gcarc等）。
 *   cclength为互相关时窗长度。
 */
void SacheadProcess(SACHEAD *ncfhd, SEGSPEC *srchd, SEGSPEC *stahd, float cclength);

/**
 * GenAllXCPaths:
 *   根据源/台路径及输出根目录，生成三种互相关输出的目录和全路径文件名（linear/pws/tfpws）。
 *   - ncf_dir      : 输出总目录
 *   - src_path     : 源路径
 *   - sta_path     : 台站路径
 *   - linear_dir   : 输出linear型互相关目录（带台网号+台站号，仅以虚拟源命名）
 *   - pws_dir      : 输出pws型目录
 *   - tfpws_dir    : 输出tfpws型目录
 *   - linear_path  : linear输出文件完整路径
 *   - pws_path     : pws输出文件完整路径
 *   - tfpws_path   : tfpws输出文件完整路径
 */
void GenAllXCPaths(
    const char *ncf_dir,
    const char *src_path,
    const char *sta_path,
    char *linear_dir, size_t linear_dir_len,
    char *pws_dir, size_t pws_dir_len,
    char *tfpws_dir, size_t tfpws_dir_len,
    char *linear_path, size_t linear_path_len,
    char *pws_path, size_t pws_path_len,
    char *tfpws_path, size_t tfpws_path_len);

#endif // GEN_NCF_PATH_H
