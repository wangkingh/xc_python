#ifndef __CU_ARG_PROC_H
#define __CU_ARG_PROC_H

#define MAX_GPU_COUNT 100

#include <getopt.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>

typedef struct ARGUTYPE
{

  char *src_files_list; // input list file of -A and -B
  char *sta_files_list;
  char *ncf_dir; // output dir for CC vector
  float cc_len;  // half length of output NCF
} ARGUTYPE;

void usage();
void ArgumentProcess(int argc, char **argv, ARGUTYPE *parg);
#endif