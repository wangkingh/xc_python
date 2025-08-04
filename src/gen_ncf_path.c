#include "gen_ncf_path.h"

char *my_strdup(const char *s)
{
    if (!s)
        return NULL;
    size_t len = strlen(s) + 1;
    char *copy = malloc(len);
    if (copy)
    {
        strcpy(copy, s);
    }
    return copy;
}

/**
 * my_strtok - split string into tokens
 *
 * @param str     the string to be split
 * @param delim   the delimiter characters
 * @param saveptr use to save the context of the string
 * @return        if there is no token, return NULL, otherwise return the token
 */
char *my_strtok(char *str, const char *delim, char **saveptr)
{
    // use the context saved in the last call
    if (str != NULL)
    {
        *saveptr = str;
    }
    // if the context is NULL, return NULL
    if (*saveptr == NULL)
    {
        return NULL;
    }

    // skip the leading delimiters
    char *start = *saveptr;
    start += strspn(start, delim);
    if (*start == '\0')
    {
        // at the end of the string, set the context to NULL
        *saveptr = NULL;
        return NULL;
    }

    // find the end of the token
    char *end = start + strcspn(start, delim);
    if (*end == '\0')
    {
        // when the token is the last one
        *saveptr = NULL;
        return start;
    }

    // use the end of the token to replace the delimiter
    *end = '\0';
    *saveptr = end + 1;

    return start;
}

// Recursively creates directories
void CreateDir(char *sPathName)
{
    char DirName[512];
    strcpy(DirName, sPathName);
    int i, len = strlen(DirName);
    for (i = 1; i < len; i++)
    {
        if (DirName[i] == '/')
        {
            DirName[i] = '\0';
            if (access(DirName, 0) != 0)
            {
                if (mkdir(DirName, 0755) == -1)
                {
                    // Check again if the directory exists after the error
                    if (access(DirName, 0) != 0)
                    {
                        printf("[INFO] Error creating %s. Permission denied\n", DirName);
                    }
                }
            }
            DirName[i] = '/';
        }
    }
    if (len > 0 && access(DirName, 0) != 0)
    {
        if (mkdir(DirName, 0755) == -1)
        {
            // Check again if the directory exists after the error
            if (access(DirName, 0) != 0)
            {
                printf("[INFO] Error creating %s. Permission denied\n", DirName);
            }
        }
    }
}

/* Split the file name */
void SplitFileName(
    const char *fname, const char *delimiter,
    char *network, char *station,
    char *year, char *jday, char *hm, char *channel)
{
    if (!fname || !delimiter || !network || !station || !year || !jday || !hm || !channel)
        return;

    char *fname_copy = my_strdup(fname); // 拷贝一份不破坏原数据
    char *saveptr = NULL;

    char *tok = my_strtok(fname_copy, delimiter, &saveptr);
    if (tok)
        strcpy(network, tok);
    else
        goto cleanup;

    tok = my_strtok(NULL, delimiter, &saveptr);
    if (tok)
        strcpy(station, tok);
    else
        goto cleanup;

    tok = my_strtok(NULL, delimiter, &saveptr);
    if (tok)
        strcpy(year, tok);
    else
        goto cleanup;

    tok = my_strtok(NULL, delimiter, &saveptr);
    if (tok)
        strcpy(jday, tok);
    else
        goto cleanup;

    tok = my_strtok(NULL, delimiter, &saveptr);
    if (tok)
        strcpy(hm, tok);
    else
        goto cleanup;

    tok = my_strtok(NULL, delimiter, &saveptr);
    if (tok)
        strcpy(channel, tok);

cleanup:
    free(fname_copy);
}
// process head-info of the ncf(XC) file
void SacheadProcess(SACHEAD *ncfhd, SEGSPEC *srchd, SEGSPEC *stahd, float cclength)
{
    /* MAKE COMMON HEADER FOR CC OUPUTS */
    *ncfhd = sac_null;
    /* Write in stla,stlo,evla,evlo*/
    ncfhd->stla = stahd->stla;
    ncfhd->stlo = stahd->stlo;
    ncfhd->evla = srchd->stla;
    ncfhd->evlo = srchd->stlo;

    /* Convert float values to double */
    double tempGcarc = ncfhd->gcarc;
    double tempAz = ncfhd->az;
    double tempBaz = ncfhd->baz;
    double tempDist = ncfhd->dist;

    int nhalfcc = (int)floorf(cclength / stahd->dt);
    int ncc = 2 * nhalfcc + 1;

    /* Calculate the distance between*/
    distkm_az_baz_Rudoe((double)ncfhd->evlo, (double)ncfhd->evla, (double)ncfhd->stlo, (double)ncfhd->stla,
                        &tempGcarc, &tempAz, &tempBaz, &tempDist);

    // Convert back to float after the function call
    ncfhd->gcarc = tempGcarc;
    ncfhd->az = tempAz;
    ncfhd->baz = tempBaz;
    ncfhd->dist = tempDist;

    /* necessary header info */
    ncfhd->iftype = 1;
    ncfhd->leven = 1;
    ncfhd->delta = stahd->dt;
    /* npts of hd should b ncfnpts+1, eg 2k+1 */
    ncfhd->npts = ncc;
    ncfhd->b = -1.0 * cclength;
    ncfhd->e = cclength;
    /* set o time to be zero */
    ncfhd->o = 0.0;
    /* END OF MAKE COMMON HEADER INFO */
}

/* Generate the output XC(Cross-Correlation) path*/
void GenAllXCPaths(
    const char *ncf_dir,
    const char *src_path,
    const char *sta_path,
    char *linear_dir, size_t linear_dir_len,
    char *pws_dir, size_t pws_dir_len,
    char *tfpws_dir, size_t tfpws_dir_len,
    char *linear_path, size_t linear_path_len,
    char *pws_path, size_t pws_path_len,
    char *tfpws_path, size_t tfpws_path_len)
{
    char src_file_name[MAXNAME], sta_file_name[MAXNAME];
    char src_net[8], src_sta[16], src_year[8], src_jday[8], src_hm[8], src_chn[16];
    char sta_net[8], sta_sta[16], sta_year[8], sta_jday[8], sta_hm[8], sta_chn[16];

    strncpy(src_file_name, basename((char *)src_path), MAXNAME - 1);
    strncpy(sta_file_name, basename((char *)sta_path), MAXNAME - 1);
    src_file_name[MAXNAME - 1] = '\0';
    sta_file_name[MAXNAME - 1] = '\0';

    SplitFileName(src_file_name, ".", src_net, src_sta, src_year, src_jday, src_hm, src_chn);
    SplitFileName(sta_file_name, ".", sta_net, sta_sta, sta_year, sta_jday, sta_hm, sta_chn);

    // 目录仅以虚拟源命名
    snprintf(linear_dir, linear_dir_len, "%s/linear/%s.%s", ncf_dir, src_net, src_sta);
    snprintf(pws_dir, pws_dir_len, "%s/pws/%s.%s", ncf_dir, src_net, src_sta);
    snprintf(tfpws_dir, tfpws_dir_len, "%s/tfpws/%s.%s", ncf_dir, src_net, src_sta);

    // 文件名以台网对.台站对.分量对命名
    snprintf(linear_path, linear_path_len, "%s/%s-%s.%s-%s.%s-%s.linear.sac",
             linear_dir, src_net, sta_net, src_sta, sta_sta, src_chn, sta_chn);

    snprintf(pws_path, pws_path_len, "%s/%s-%s.%s-%s.%s-%s.pws.sac",
             pws_dir, src_net, sta_net, src_sta, sta_sta, src_chn, sta_chn);

    snprintf(tfpws_path, tfpws_path_len, "%s/%s-%s.%s-%s.%s-%s.tfpws.sac",
             tfpws_dir, src_net, sta_net, src_sta, sta_sta, src_chn, sta_chn);
}
