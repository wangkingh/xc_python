#ifndef _GEN_PAIR_H
#define _GEN_PAIR_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

#define MAX_LINE_LENGTH 1024

typedef struct
{
    int year;
    int jday;
    int hourminute;
} TimeInfo;

typedef struct
{
    char filename[MAX_LINE_LENGTH];
    char network[8];
    char station[16];
    char channel[16];
    TimeInfo time;
} FileEntry;

typedef struct
{
    char source_path[MAX_LINE_LENGTH];
    char station_path[MAX_LINE_LENGTH];
    TimeInfo time;
    int index;
    // 下面是可选，为了方便后续输出命名和分组
    char src_network[8], src_station[16], src_channel[16];
    char sta_network[8], sta_station[16], sta_channel[16];
} FilePair;

// 文件配对核心函数
void find_matching_files(const char *filelist1, const char *filelist2, FilePair **matches, size_t *match_count);

#endif
