#include "arguproc.h"

/* parse command line arguments */
void ArgumentProcess(int argc, char **argv, ARGUTYPE *parg)
{
  int c;

  parg->src_files_list = NULL;
  parg->sta_files_list = NULL;
  parg->ncf_dir = NULL;
  parg->cc_len = 0;

  /* check argument */
  if (argc <= 1)
  {
    usage();
    exit(-1);
  }

  /* new stype parsing command line options */
  while ((c = getopt(argc, argv, "A:B:O:C:")) != -1)
  {
    switch (c)
    {
    case 'A':
      parg->src_files_list = optarg;
      break;
    case 'B':
      parg->sta_files_list = optarg;
      break;
    case 'O':
      parg->ncf_dir = optarg;
      break;
    case 'C':
      parg->cc_len = atof(optarg);
      break;
    }
  }

  /* end of parsing command line arguments */
}

void usage()
{
  fprintf(
      stderr,
      "\nUsage:\n"
      "xc_for_big -A virt_src_lst -B virt_sta_dir -C halfCCLength -O outputdir\n"
      "Options:\n"
      "    -A Specify the list file of input files for the 1st station, eg virtual "
      "source\n"
      "    -B Specify the list file of input files for the 2nd station, eg virtual "
      "station\n"
      "    -O Specify the output directory for NCF files as sac format\n"
      "    -C Half of cclenth (in seconds).\n"
      "Version:\n"
      "  last update by wangjx@20250729\n"
      "  cuda version\n");
}