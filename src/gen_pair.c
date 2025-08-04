#include "gen_pair.h"
#include <ctype.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define INITIAL_ALLOC 99999 // 初始分配，可以根据实际情况调整

// 去除字符串尾部空白（含换行）
void trim_string(char *str)
{
    int len = strlen(str);
    while (len > 0 && isspace((unsigned char)str[len - 1]))
    {
        str[len - 1] = '\0';
        len--;
    }
}

// 解析文件名各字段（台网、台站、年、积日、时分、通道、扩展名）
int parse_filename(const char *filepath, FileEntry *entry)
{
    const char *basename = strrchr(filepath, '/');
    if (!basename)
        basename = filepath;
    else
        basename++;

    char net[8], sta[16], channel[16], ext[16];
    int year, day, hourMinute;

    int extracted = sscanf(
        basename,
        "%7[^.].%15[^.].%d.%d.%d.%15[^.].%15s",
        net, sta, &year, &day, &hourMinute, channel, ext);
    if (extracted == 7)
    {
        strncpy(entry->network, net, sizeof(entry->network) - 1);
        entry->network[sizeof(entry->network) - 1] = '\0';
        strncpy(entry->station, sta, sizeof(entry->station) - 1);
        entry->station[sizeof(entry->station) - 1] = '\0';
        strncpy(entry->channel, channel, sizeof(entry->channel) - 1);
        entry->channel[sizeof(entry->channel) - 1] = '\0';
        entry->time.year = year;
        entry->time.jday = day;
        entry->time.hourminute = hourMinute;
        strncpy(entry->filename, filepath, sizeof(entry->filename) - 1);
        entry->filename[sizeof(entry->filename) - 1] = '\0';
        return 1;
    }
    return 0;
}

// 时间顺序比较
int compare_entries(const void *a, const void *b)
{
    const FileEntry *entry1 = (const FileEntry *)a;
    const FileEntry *entry2 = (const FileEntry *)b;
    if (entry1->time.year != entry2->time.year)
        return (entry1->time.year > entry2->time.year) - (entry1->time.year < entry2->time.year);
    if (entry1->time.jday != entry2->time.jday)
        return (entry1->time.jday > entry2->time.jday) - (entry1->time.jday < entry2->time.jday);
    if (entry1->time.hourminute != entry2->time.hourminute)
        return (entry1->time.hourminute > entry2->time.hourminute) - (entry1->time.hourminute < entry2->time.hourminute);
    return 0;
}

// 读入一个列表文件（每行为全路径）到 FileEntry 数组
int process_file_list(const char *file_name, FileEntry **entries, size_t *count)
{
    FILE *file = fopen(file_name, "r");
    if (!file)
    {
        fprintf(stderr, "Unable to open file %s\n", file_name);
        *entries = NULL;
        *count = 0;
        return -1;
    }

    size_t alloc_size = INITIAL_ALLOC;
    *entries = (FileEntry *)malloc(alloc_size * sizeof(FileEntry));
    if (*entries == NULL)
    {
        fprintf(stderr, "Unable to allocate memory for entries\n");
        fclose(file);
        *count = 0;
        return -1;
    }

    char line[MAX_LINE_LENGTH];
    *count = 0;
    while (fgets(line, sizeof(line), file))
    {
        trim_string(line);
        if (parse_filename(line, &(*entries)[*count]))
        {
            (*count)++;
            // 自动扩容
            if (*count >= alloc_size)
            {
                alloc_size *= 2;
                FileEntry *tmp = (FileEntry *)realloc(*entries, alloc_size * sizeof(FileEntry));
                if (tmp == NULL)
                {
                    fprintf(stderr, "Unable to reallocate memory for entries\n");
                    free(*entries);
                    fclose(file);
                    *entries = NULL;
                    *count = 0;
                    return -1;
                }
                *entries = tmp;
            }
        }
    }
    fclose(file);

    // 可选：如果 *count 太小可以收缩内存
    if (*count > 0)
    {
        FileEntry *tmp = (FileEntry *)realloc(*entries, *count * sizeof(FileEntry));
        if (tmp != NULL)
        {
            *entries = tmp;
        }
    }

    return 0; // 成功
}
// 在两个文件列表中匹配“时间字段”完全一致的文件对
void find_matching_files(const char *filelist1, const char *filelist2, FilePair **matches, size_t *match_count)
{
    FileEntry *entries1 = NULL, *entries2 = NULL;
    size_t count1 = 0, count2 = 0;

    // 读取文件列表，填充 entries1, entries2 和计数
    if (process_file_list(filelist1, &entries1, &count1) != 0)
    {
        fprintf(stderr, "读取 %s 失败\n", filelist1);
        *matches = NULL;
        *match_count = 0;
        return;
    }
    if (process_file_list(filelist2, &entries2, &count2) != 0)
    {
        fprintf(stderr, "读取 %s 失败\n", filelist2);
        free(entries1);
        *matches = NULL;
        *match_count = 0;
        return;
    }

    // 排序
    qsort(entries1, count1, sizeof(FileEntry), compare_entries);
    qsort(entries2, count2, sizeof(FileEntry), compare_entries);

    *match_count = 0;
    size_t max_matches = count1 < count2 ? count1 : count2;

    // 内存分配
    *matches = (FilePair *)malloc(max_matches * sizeof(FilePair));
    if (*matches == NULL && max_matches > 0)
    {
        fprintf(stderr, "分配内存失败\n");
        free(entries1);
        free(entries2);
        *match_count = 0;
        return;
    }

    size_t i = 0, j = 0;
    while (i < count1 && j < count2)
    {
        int cmp = compare_entries(&entries1[i], &entries2[j]);
        if (cmp == 0)
        {
            // 字符串安全拷贝，全部用 snprintf
            snprintf((*matches)[*match_count].source_path, sizeof((*matches)[*match_count].source_path), "%s", entries1[i].filename);
            snprintf((*matches)[*match_count].station_path, sizeof((*matches)[*match_count].station_path), "%s", entries2[j].filename);

            // 时间字段直接赋值
            (*matches)[*match_count].time.year = entries1[i].time.year;
            (*matches)[*match_count].time.jday = entries1[i].time.jday;
            (*matches)[*match_count].time.hourminute = entries1[i].time.hourminute;

            // 其它描述字段全部安全拷贝
            snprintf((*matches)[*match_count].src_network, sizeof((*matches)[*match_count].src_network), "%s", entries1[i].network);
            snprintf((*matches)[*match_count].src_station, sizeof((*matches)[*match_count].src_station), "%s", entries1[i].station);
            snprintf((*matches)[*match_count].src_channel, sizeof((*matches)[*match_count].src_channel), "%s", entries1[i].channel);

            snprintf((*matches)[*match_count].sta_network, sizeof((*matches)[*match_count].sta_network), "%s", entries2[j].network);
            snprintf((*matches)[*match_count].sta_station, sizeof((*matches)[*match_count].sta_station), "%s", entries2[j].station);
            snprintf((*matches)[*match_count].sta_channel, sizeof((*matches)[*match_count].sta_channel), "%s", entries2[j].channel);

            (*matches)[*match_count].index = *match_count;
            (*match_count)++;
            i++;
            j++;
        }
        else if (cmp < 0)
        {
            i++;
        }
        else
        {
            j++;
        }
    }

    // 释放内存
    free(entries1);
    free(entries2);

    // 如果最终没有找到匹配对，释放 matches
    if (*match_count == 0 && *matches != NULL)
    {
        free(*matches);
        *matches = NULL;
    }
}