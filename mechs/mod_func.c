#include <stdio.h>
#include "hocdec.h"
#define IMPORT extern __declspec(dllimport)
IMPORT int nrnmpi_myid, nrn_nobanner_;

extern void _IM_reg();
extern void _IT_reg();
extern void _ITGHK_reg();
extern void _ar_reg();
extern void _cad_reg();
extern void _cadecay_reg();
extern void _cal_reg();
extern void _cat_a_reg();
extern void _hh2_reg();
extern void _htc_reg();
extern void _k2_reg();
extern void _ka_reg();
extern void _kahp_slower_reg();
extern void _kc_reg();
extern void _kdr_fs_reg();
extern void _km_reg();
extern void _naf2_reg();
extern void _napf_reg();

void modl_reg(){
	//nrn_mswindll_stdio(stdin, stdout, stderr);
    if (!nrn_nobanner_) if (nrnmpi_myid < 1) {
	fprintf(stderr, "Additional mechanisms from files\n");

fprintf(stderr," IM.mod");
fprintf(stderr," IT.mod");
fprintf(stderr," ITGHK.mod");
fprintf(stderr," ar.mod");
fprintf(stderr," cad.mod");
fprintf(stderr," cadecay.mod");
fprintf(stderr," cal.mod");
fprintf(stderr," cat_a.mod");
fprintf(stderr," hh2.mod");
fprintf(stderr," htc.mod");
fprintf(stderr," k2.mod");
fprintf(stderr," ka.mod");
fprintf(stderr," kahp_slower.mod");
fprintf(stderr," kc.mod");
fprintf(stderr," kdr_fs.mod");
fprintf(stderr," km.mod");
fprintf(stderr," naf2.mod");
fprintf(stderr," napf.mod");
fprintf(stderr, "\n");
    }
_IM_reg();
_IT_reg();
_ITGHK_reg();
_ar_reg();
_cad_reg();
_cadecay_reg();
_cal_reg();
_cat_a_reg();
_hh2_reg();
_htc_reg();
_k2_reg();
_ka_reg();
_kahp_slower_reg();
_kc_reg();
_kdr_fs_reg();
_km_reg();
_naf2_reg();
_napf_reg();
}
