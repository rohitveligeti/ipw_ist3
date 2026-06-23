from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer


# settings
M_IMPUTATIONS = 20
SEED = 0
MAX_ITER = 30
DROP_THRESHOLD = 0.99


# excluded columns
EXCLUDE = {
    "ist1": {
        # ids / admin / timing
        "HOSPNUM", "CNTRYNUM", "RDATE", "HOURLOCAL", "MINLOCAL", "DAYLOCAL",
        "FU1_RECD", "FU2_DONE", "FU1_COMP", "NCCODE",
        # free text
        "DMAJNCHX", "DSIDEX", "DNOSTRKX", "DDEADX", "FDEADX",
        # post-baseline event dates (days from randomisation)
        "DMAJNCHD", "DSIDED", "DRSISCD", "DRSHD", "DRSUNKD", "DPED",
        "DALIVED", "DDEADD", "FLASTD", "FDEADD",
        # in-hospital treatments (14-day form) -- post-randomisation
        "DASP14", "DASPLT", "DLH14", "DMH14", "DHH14", "ONDRUG", "DSCH",
        "DIVH", "DAP", "DOAC", "DGORM", "DSTER", "DCAA", "DHAEMD",
        "DCAREND", "DTHROMB",
        # in-hospital events / final diagnosis -- post-randomisation
        "DMAJNCH", "DSIDE", "DDIAGISC", "DDIAGHA", "DDIAGUN", "DNOSTRK",
        "DRSISC", "DRSH", "DRSUNK", "DPE", "DALIVE", "DPLACE", "DDEAD",
        "DDEADC", "FDEADC", "FPLACE", "FAP", "FOAC",
        # deterministic / derived (incl. model-predicted probabilities)
        "DIED", "TD", "EXPDD", "EXPD6", "EXPD14", "SET14D", "ID14",
        "DEAD1", "DEAD2", "DEAD3", "DEAD4", "DEAD5", "DEAD6", "DEAD7", "DEAD8",
        "H14", "ISC14", "NK14", "STRK14", "HTI14", "PE14", "DVT14",
        "TRAN14", "NCB14", "CMPLASP", "CMPLHEP",
        # IST-1's own randomised arms (aspirin/heparin) -- not covariates,
        # not the treatment of interest for the alteplase transport
        "RXASP", "RXHEP",
        # redundant outcome components (OCCODE is the kept outcome)
        "FDEAD", "FRECOVER", "FDENNIS",
    },
    "ist3": {
        # ids / admin / timing
        "randhosp_id", "randpat_id", "phase", "randyear", "randmonth",
        "randhour", "randmin",
        # free text / code fields
        "randvioltype", "deathcode", "final_status", "yrfu_code",
        "waiver_code", "extracranial_bleed_site", "other_effect_code",
        "nostartcode", "haltcode",
        # constants
        "nobleed_rand", "missing6", "nslesion2", "nslesion3", "nslesion4",
        # derived / deterministic re-codings
        "pred_nihss", "konprob", "agecat", "ageimp", "age_true",
        "ordinal6", "ordinal18", "aliveind6", "alivefav6", "deadordep6",
        "aliveind18", "alivefav18", "deadordep18", "imputed6", "missing18",
        "vis_infarct", "apca", "subinf1", "cbzinf1", "cinf1", "stem1",
        "aca1", "pca1", "R_infarct_size", "R_infarct_territory",
        "R_hypodensity", "R_swelling", "R_hyperdense_arteries", "R_atrophy",
        "R_whitematter", "R_oldlesion", "R_nonstroke_lesion", "R_isch_change",
        "R_mca_aspects", "R_tot_aspects", "R_hyperdensity",
        "surv6", "censor6", "surv18", "censor18",
        "disab_unknown6", "vital_and_disabunknown6",
        "disab_unknown18", "vital_and_disabunknown18", "plan18", "UKextra",
        # post-randomisation treatment / infusion / process
        "recinfus", "gotbolus", "infus_start", "infus_halt", "totdose",
        "sbpstart", "sbp30min", "sbp60min", "sbp24h",
        "dbpstart", "dbp30min", "dbp60min", "dbp24h",
        "treatdelay", "recR", "recP", "P_scantype", "P_scannorm", "rec7",
        "consent_type",
        "aspirin_day1", "antiplatelet_day1", "lowdose_heparin_day1",
        "full_anticoag_day1", "lowerBP_day1", "nontrial_thromb_day1",
        "iv_fluids_day1", "insulin_day1",
        "aspirin_days2to7", "antiplatelet_days2to7", "lowdose_heparin_days2to7",
        "full_anticoag_days2to7", "lowerBP_days2to7", "nontrial_thromb_days2to7",
        "nasogastric_days2to7", "antibiotics_days2to7",
        "findiag7", "brainsite7", "haem_type7", "nonstroke_type7",
        "med_adno", "critcareno", "strk_unitno", "genwardno",
        "adjudicated", "sevendaycase", "sich7",
        "myocard_infarct", "extracranial_bleed", "allergic_reaction",
        "other_effect", "adverse_reaction",
        "gcs_eye_7", "gcs_motor_7", "gcs_verbal_7",
        "liftarms_7", "ablewalk_7", "indepinadl_7", "destination",
        "recsix", "sixmonthform", "sixcompleted_by",
        "mobility6", "selfcare6", "activities6", "pain6", "anxiety6",
        "gotprobs6", "needhelp6", "walkhelp6", "speakprob6",
        "aspirin6", "bloodthin6", "clotbust6", "stocking6",
        "wherelive6", "howlive6", "euroqol6",
        "receighteen", "eighteenmonthform", "eighteencompleted_by",
        "mobility18", "selfcare18", "activities18", "pain18", "anxiety18",
        "gotprobs18", "needhelp18", "walkhelp18", "speakprob18",
        "aspirin18", "bloodthin18", "clotbust18", "stocking18",
        "wherelive18", "howlive18", "euroqol18",
        "event_days", "time_to_PH", "PH_haemorrhage",
        # other outcomes / post-baseline (keep only ohs6 as the single outcome)
        "dead7", "dead6mo", "ohs18",
        # adjudicated side of lesion uses post-treatment P-scan / 7-day data
        "asl",
        # redundant: gcs_score_rand = eye+motor+verbal exactly; treatment == itt_treat
        "gcs_score_rand", "treatment",
        # post-treatment expert-read R-scan detail block (no IST-1 analogue)
        "R_acuteic", "hypodeg", "hypodegsite", "mca", "affmca",
        "aspcau", "asplen", "aspins", "aspint",
        "aspm1", "aspm2", "aspm3", "aspm4", "aspm5", "aspm6",
        "oial", "aca", "pca", "subinf", "cbzinf", "cinf", "stem", "tisswell",
        "hdart1", "hdart2", "hdart3", "hdart4", "hdart5", "hdart6", "hdart7",
        "seclesion", "redbtvola", "redbtvolb", "wmla", "wmlp",
        "oldlesion", "oldlesion1", "oldlesion2", "oldlesion3", "oldlesion4",
        "oldlesion5", "oldlesion6", "nslesion", "nslesion1", "nslesion5",
        "scanqual",
    },
}

# Sentinel values we need to consider as nan values
SENTINELS = {
    "ist1": {
        "OCCODE": [0, 9],
    },
    "ist3": {
        "__yndq__": [20, 30, 40],   # YNDQ "not answered / form not returned / not asked"
        "anticoag_pre": [-1],       # -1 = unknown
    },
}


# locate dirs
def find_dirs(start):
    for p in [start, *start.parents]:
        if (p / "preprocessing" / "raw").is_dir():
            return p / "preprocessing" / "raw", p / "preprocessing" / "mice"
    raise FileNotFoundError("Could not locate preprocessing/raw/ above this file.")


# cleaning
def clean_frame(df):
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    return df


def recode_sentinels(df, name):
    df = df.copy()
    spec = SENTINELS.get(name, {})
    yndq_codes = spec.get("__yndq__", [])
    for c in df.columns:
        if c in spec and c != "__yndq__":
            df[c] = df[c].replace(spec[c], np.nan)
        if yndq_codes and pd.api.types.is_numeric_dtype(df[c]):
            if set(pd.unique(df[c].dropna())) & set(yndq_codes):
                df[c] = df[c].replace(yndq_codes, np.nan)
    return df


def preprocess(df, name):
    df = clean_frame(df)
    df = recode_sentinels(df, name)
    return df


def classify(df, name):
    exclude = EXCLUDE.get(name, set())
    cont, cat, passthrough = [], [], []
    for c in df.columns:
        s = df[c]
        if (c in exclude
                or s.isna().mean() > DROP_THRESHOLD 
                or s.nunique(dropna=True) <= 1): 
            passthrough.append(c)
        elif pd.api.types.is_numeric_dtype(s):
            cont.append(c)
        else:
            cat.append(c)
    return cont, cat, passthrough


# mice steps: encode / impute / decode
def _is_binary(s):
    vals = set(pd.unique(s.dropna()))
    return len(vals) > 0 and vals.issubset({0, 1})


def _is_integerish(s):
    obs = s.dropna().to_numpy(dtype=float)
    return obs.size > 0 and np.all(obs % 1 == 0)


def encode_matrix(df, cont, cat):
    data = {c: df[c].astype(float) for c in cont}
    cat_levels = {}
    for c in cat:
        codes, levels = pd.factorize(df[c], use_na_sentinel=True)
        codes = codes.astype(float)
        codes[codes == -1] = np.nan
        data[c + "__code__"] = codes
        cat_levels[c + "__code__"] = list(levels)
    matrix = pd.DataFrame(data, index=df.index) if data else None
    return matrix, cat_levels


def impute_matrix(matrix, seed):
    mu, sd = matrix.mean(), matrix.std().replace(0, 1.0)
    imputer = IterativeImputer(
        random_state=seed,
        sample_posterior=True,
        max_iter=MAX_ITER,
        verbose=1,
    )
    z = imputer.fit_transform((matrix - mu) / sd)
    return pd.DataFrame(z, columns=matrix.columns, index=matrix.index) * sd + mu


def decode_matrix(out, df, matrix, filled, cat_levels):
    for key in matrix.columns:
        is_code = key.endswith("__code__")
        base = key[:-len("__code__")] if is_code else key
        mask = df[base].isna()
        if not mask.any():
            continue
        vals = filled.loc[mask, key]
        if is_code:
            levels = cat_levels[key]
            idx = np.clip(np.rint(vals.to_numpy()).astype(int), 0, len(levels) - 1)
            out.loc[mask, base] = [levels[i] for i in idx]
        elif _is_binary(df[base]):
            out.loc[mask, base] = np.clip(np.rint(vals), 0, 1)
        elif _is_integerish(df[base]):
            out.loc[mask, base] = np.rint(vals)
        else:
            out.loc[mask, base] = vals
    return out


def impute_frame(df, cont, cat, seed):
    out = df.copy()
    matrix, cat_levels = encode_matrix(df, cont, cat)
    if matrix is None:
        return out
    filled = impute_matrix(matrix, seed)
    return decode_matrix(out, df, matrix, filled, cat_levels)


def process(name, df, out_dir):
    df = preprocess(df, name)
    cont, cat, passthrough = classify(df, name)
    n_impute = len(cont) + len(cat)
    missing = int(df[cont + cat].isna().sum().sum()) if n_impute else 0

    print(f"\n--- {name}: {len(df)} rows x {df.shape[1]} cols "
          f"({n_impute} imputed, {len(passthrough)} passthrough), {missing} missing cells ---")
    print(f"    imputed columns: {sorted(cont + cat)}")
    dest = out_dir / "imputed2" / name
    dest.mkdir(parents=True, exist_ok=True)

    for i in range(M_IMPUTATIONS):
        seed_i = SEED + i
        t0 = time.perf_counter()
        completed = impute_frame(df, cont, cat, seed_i)
        path = dest / f"imp{i + 1}.csv"
        completed.to_csv(path, index=False)
        print(f"  imp {i + 1}/{M_IMPUTATIONS} (seed={seed_i}) -> {path.relative_to(out_dir)} "
              f"({time.perf_counter() - t0:.1f}s)")


def main():
    raw_dir, out_dir = find_dirs(Path(__file__).resolve().parent)
    print(f"raw: {raw_dir}\nout: {out_dir}")

    ist1, ist3 = raw_dir / "ist1.csv", raw_dir / "ist3.csv"
    if not ist1.exists() and not ist3.exists():
        sys.exit("No raw datasets found.")
    if ist1.exists():
        process("ist1", pd.read_csv(ist1, low_memory=False), out_dir)
    if ist3.exists():
        process("ist3", pd.read_csv(ist3, low_memory=False), out_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()