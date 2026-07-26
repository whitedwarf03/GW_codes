import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import pandas as pd
from collections import defaultdict, deque
import numpy as np
import h5py
import sys
import warnings
warnings.filterwarnings("ignore", "Wswiglal-redir-stdio")
import matplotlib.pyplot as plt
import pandas as pd
from pycbc.psd import from_numpy_arrays
from pycbc.filter import matched_filter
from pycbc.noise import noise_from_psd
import glob
import h5py
from multiprocessing import Pool
from pycbc.psd import from_numpy_arrays
from pycbc.filter import matched_filter
from pycbc.waveform import get_td_waveform
import multiprocessing


def generate_temp(mass1, mass2):
    template, _ = get_td_waveform(
        approximant="SpinTaylorT4",
        mass1=mass1,
        mass2=mass2,
        spin1z=0.0,
        spin2z=0.0,
        delta_t=1.0 / sample_rate,
        f_lower=flow
    )
    template.resize(num_samples)
    return template

def triggers_from_noise(snr_ts, snr_thresh=4.0, deadtime=0.05, flow=15.0):
    times = snr_ts.sample_times.numpy()
    snr = abs(snr_ts.numpy())
    mask = snr >= snr_thresh
    trigger_times = []
    trigger_snrs = []
    last_time = -np.inf
    for t, s, m in zip(times, snr, mask):
        if not m:
            continue
        if t - last_time < deadtime:
            continue
        trigger_times.append(t)
        trigger_snrs.append(s)
        last_time = t
    return pd.DataFrame({"time": trigger_times, "snr": trigger_snrs})

def find_ge2_coincs_zero_lag(trig_dict, window=0.01, snr_thresh=4.0):
    """
    Find unique coincidences where at least 2 out of 3 detectors
    have triggers above snr_thresh within +/- window.

    trig_dict:
        {
          "H1": dataframe with columns ["time", "snr"],
          "L1": dataframe with columns ["time", "snr"],
          "I1": dataframe with columns ["time", "snr"]
        }

    returns:
        dataframe of unique >=2 detector coincidence events
    """

    detectors = list(trig_dict.keys())

    # clean and assign unique trigger IDs
    clean = {}
    trigger_info = {}

    for det in detectors:
        df = trig_dict[det].copy()
        df = df[df["snr"] > snr_thresh].sort_values("time").reset_index(drop=True)
        df["det"] = det
        df["tid"] = [f"{det}_{i}" for i in range(len(df))]
        clean[det] = df

        for _, row in df.iterrows():
            trigger_info[row["tid"]] = {
                "det": det,
                "time": row["time"],
                "snr": row["snr"],
            }

    # pairwise coincidence edges
    edges = []
    for i in range(len(detectors)):
        for j in range(i + 1, len(detectors)):
            d1 = detectors[i]
            d2 = detectors[j]
            df1 = clean[d1]
            df2 = clean[d2]
            t1 = df1["time"].to_numpy()
            t2 = df2["time"].to_numpy()
            j0 = 0
            for a in range(len(df1)):
                while j0 < len(df2) and t2[j0] < t1[a] - window:
                    j0 += 1
                b = j0
                while b < len(df2) and t2[b] <= t1[a] + window:
                    tid1 = df1.iloc[a]["tid"]
                    tid2 = df2.iloc[b]["tid"]
                    edges.append((tid1, tid2))
                    b += 1

    if len(edges) == 0:
        return pd.DataFrame()
    
    # graph merge to avoid double counting
    graph = defaultdict(list)
    for a, b in edges:
        graph[a].append(b)
        graph[b].append(a)

    visited = set()
    events = []

    for node in graph:
        if node in visited:
            continue
        q = deque([node])
        visited.add(node)
        component = []
        while q:
            u = q.popleft()
            component.append(u)
            for v in graph[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        # group by detector
        det_to_trigs = defaultdict(list)
        for tid in component:
            info = trigger_info[tid]
            det_to_trigs[info["det"]].append(info)

        # choose loudest trigger per detector
        chosen = {}
        for det, trigs in det_to_trigs.items():
            chosen[det] = max(trigs, key=lambda x: x["snr"])

        times = np.array([chosen[d]["time"] for d in chosen])
        snrs = np.array([chosen[d]["snr"] for d in chosen])

        event = {
            "time": np.mean(times),
            "n_det": len(chosen),
            "detectors": ",".join(sorted(chosen.keys())),
            "network_snr": np.sqrt(np.sum(snrs**2)),
        }
        for det in detectors:
            if det in chosen:
                event[f"{det}_time"] = chosen[det]["time"]
                event[f"{det}_snr"] = chosen[det]["snr"]
            else:
                event[f"{det}_time"] = np.nan
                event[f"{det}_snr"] = np.nan
        events.append(event)
    events = pd.DataFrame(events)
    events = events.sort_values("time").reset_index(drop=True)
    return events

def time_slide_bg_ge2_multi(trig_dict, window, snr_thresh, dt_slide, nslide):
    bg_double = []
    bg_triple = []
    detectors = list(trig_dict.keys())
    for slide_det in detectors:
        for k in range(-nslide, nslide + 1):
            if k == 0:
                continue
            shifted = {d: trig_dict[d].copy() for d in detectors}
            shifted[slide_det]["time"] += k * dt_slide
            coincs = find_ge2_coincs_zero_lag(
                shifted,
                window=window,
                snr_thresh=snr_thresh
            )
            if len(coincs) == 0:
                continue
            double = coincs[coincs["n_det"] == 2]
            triple = coincs[coincs["n_det"] == 3]
            if len(double) > 0:
                bg_double.extend(double["network_snr"].to_numpy())
            if len(triple) > 0:
                bg_triple.extend(triple["network_snr"].to_numpy())
    return np.array(bg_double), np.array(bg_triple)

def run_one_template(args):
    mass1, mass2, idx = args

    hp = generate_temp(mass1, mass2)

    snr_L = matched_filter(hp, noise_L, psd=psd_L, low_frequency_cutoff=flow)
    snr_H = matched_filter(hp, noise_H, psd=psd_H, low_frequency_cutoff=flow)
    snr_I = matched_filter(hp, noise_I, psd=psd_I, low_frequency_cutoff=flow)

    trig = {
        "L1": triggers_from_noise(snr_L, snr_thresh=snr_thresh, deadtime=deadtime),
        "H1": triggers_from_noise(snr_H, snr_thresh=snr_thresh, deadtime=deadtime),
        "I1": triggers_from_noise(snr_I, snr_thresh=snr_thresh, deadtime=deadtime),
    }

    bg_double, bg_triple = time_slide_bg_ge2_multi(
        trig_dict=trig,
        window=coinc_window,
        snr_thresh=snr_thresh,
        dt_slide=dt_slide,
        nslide=nslide
    )

    print(f"template {idx}: double={len(bg_double)}, triple={len(bg_triple)}", flush=True)
    return bg_double, bg_triple


NPROC = 20

sample_rate = 2048
delta_t = 1 / sample_rate
duration = 512
delta_f = 1 / duration
flow = 15.0

num_samples = int(sample_rate * duration)
flen = (num_samples // 2) + 1
Tseg = num_samples * delta_t

coinc_window = 0.03
nslide = 10
dt_slide = 0.1

snr_thresh = 4.0
deadtime = 0.05

OUTDIR = "./output_3det/"
os.makedirs(OUTDIR, exist_ok=True)

data = np.loadtxt("AplusDesign.txt")

frequency = data[:, 0]
psd_values = data[:, 1]

psd_LIGO_O5 = from_numpy_arrays(
    frequency,
    psd_values,
    flen,
    delta_f,
    flow
)

psd_H = psd_LIGO_O5
psd_L = psd_LIGO_O5
psd_I = psd_LIGO_O5

if len(sys.argv) > 1:
    bank_index = int(sys.argv[1])
else:
    bank_index = 0

noise_L = noise_from_psd(num_samples, delta_t, psd_LIGO_O5, seed=10)
noise_H = noise_from_psd(num_samples, delta_t, psd_LIGO_O5, seed=20)
noise_I = noise_from_psd(num_samples, delta_t, psd_LIGO_O5, seed=30)


# ---------------- main run ----------------

if __name__ == "__main__":

    BANKDIR = "./split_banks_100"
    bank_files = sorted(glob.glob(f"{BANKDIR}/*.hdf"))

    print("Running on PC", flush=True)
    print("NPROC =", NPROC, flush=True)
    print("duration =", duration, flush=True)
    print("sample_rate =", sample_rate, flush=True)
    print("coinc_window =", coinc_window, flush=True)
    print("nslide =", nslide, flush=True)
    print("dt_slide =", dt_slide, flush=True)
    print("Number of bank files found:", len(bank_files), flush=True)

    for bank_index, bank_file in enumerate(bank_files):
        print("\n-----------------------------------", flush=True)
        print("Running bank_index =", bank_index, flush=True)
        print("Bank file =", bank_file, flush=True)

        with h5py.File(bank_file, "r") as f:
            print("HDF5 keys:", list(f.keys()), flush=True)
            mass1 = f["mass1"][:]
            mass2 = f["mass2"][:]

        print("Number of templates in this bank:", len(mass1), flush=True)
        jobs = [(m1, m2, i) for i, (m1, m2) in enumerate(zip(mass1, mass2))]    
        all_bg_double = []
        all_bg_triple = []

        ctx = multiprocessing.get_context("fork")
        with ctx.Pool(NPROC, maxtasksperchild=1) as pool:
            for bg_double, bg_triple in pool.imap_unordered(run_one_template, jobs, chunksize=1):

                if bg_double.size > 0:
                    all_bg_double.append(bg_double)

                if bg_triple.size > 0:
                    all_bg_triple.append(bg_triple)

        if len(all_bg_double) > 0:
            all_bg_double = np.concatenate(all_bg_double)
        else:
            all_bg_double = np.array([])

        if len(all_bg_triple) > 0:
            all_bg_triple = np.concatenate(all_bg_triple)
        else:
            all_bg_triple = np.array([])

        np.save(
            f"{OUTDIR}/bg_double_timeslide_bank_{bank_index}.npy",
            all_bg_double
        )

        np.save(
            f"{OUTDIR}/bg_triple_timeslide_bank_{bank_index}.npy",
            all_bg_triple
        )

        print("Saved:", f"{OUTDIR}/bg_double_timeslide_bank_{bank_index}.npy", flush=True)
        print("Saved:", f"{OUTDIR}/bg_triple_timeslide_bank_{bank_index}.npy", flush=True)

        print("Total double bg events:", len(all_bg_double), flush=True)
        print("Total triple bg events:", len(all_bg_triple), flush=True)

    print("\nAll banks done.", flush=True)
    print("over", flush=True)
