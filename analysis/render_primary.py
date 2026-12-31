"""Render vector figures and LaTeX table snippets from the paired analysis."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

LEVELS = {
    "H": "Severity score H", "S": "Severity score S",
    "total_errors": "All errors", "omissions": "Omissions",
    "contradictions": "Contradictions", "unsupported_additions": "Unsupported additions",
    "commission": "Legacy commissions", "high_tier": "Tier 1–2 errors",
    "high_tier_omissions": "Tier 1–2 omissions", "H_per_100_facts": "H per 100 required facts",
    "omissions_per_100_facts": "Omissions per 100 required facts",
    "coverage_pct": "Required facts correctly represented (%)",
    "uncertain_target_pct": "Uncertain required facts (%)", "wer_pct": "WER (%)",
    "N1": "Tier 1 errors", "N2": "Tier 2 errors", "N3": "Tier 3 errors", "N4": "Tier 4 errors",
}

NOISY=["13","8","-2"]
ALL=["clean",*NOISY]
SNR={"clean":"Clean","13":"+13 dB","8":"+8 dB","-2":"−2 dB"}
SCORER={"sol":("Sol common-reference","#006B6C","o"),"legacy":("Legacy grading","#9E4A24","s")}
GRID="#E2E8EB"
INK="#26343E"


def style():
    plt.rcParams.update({
        "font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,
        "axes.spines.left":False,"axes.edgecolor":"#9BA8AD","axes.labelcolor":INK,
        "xtick.color":INK,"ytick.color":INK,"text.color":INK,"axes.axisbelow":True,
        "legend.frameon":False,"pdf.fonttype":42,"svg.fonttype":"none",
    })


def export(fig, folder, title):
    for ext in ("pdf","svg","png"):
        fig.savefig(folder/f"{title}.{ext}",dpi=220,bbox_inches="tight",pad_inches=0.12,facecolor="white")
    plt.close(fig)


def plot_intervals(ax,r,x,series):
    label,color,marker=series
    delta=r.delta.to_numpy()
    ax.errorbar(x,delta,yerr=[delta-r.ci_low.to_numpy(),r.ci_high.to_numpy()-delta],
                color=color,marker=marker,label=label,lw=1.6,capsize=4,ms=5.4,elinewidth=1.25)


def categorical_axis(ax,snrs):
    ax.set_xticks(range(len(snrs)),[SNR[s] for s in snrs])
    ax.grid(axis="y",color=GRID,lw=0.75)
    ax.tick_params(axis="y",length=0)


def severity(effects, folder):
    fig,axs=plt.subplots(1,2,figsize=(8.5,3.65),layout="constrained")
    for i,(m,title) in enumerate([("H","A   H (3, 2, 1, 0)"),("S","B   S (4, 3, 2, 1)")]):
        ax=axs[i]
        for scorer,series in SCORER.items():
            frame=effects.query("scorer == @scorer and metric == @m").set_index("snr").loc[NOISY]
            plot_intervals(ax,frame,np.arange(3),series)
        ax.axhline(0,color="#708088",lw=0.85)
        categorical_axis(ax,NOISY)
        ax.set_xlabel("Noise condition")
        ax.set_ylabel("Paired change versus clean (points)")
        ax.set_title(title,loc="left",fontsize=11,fontweight="semibold")
    axs[0].legend(loc="upper left",fontsize=8.5)
    export(fig,folder,"paired_severity_dose_response")


def forest(consultation,effects,folder):
    pt=consultation.query("snr == '-2' and metric == 'H'").pivot(index="consult",columns="scorer",values="delta").sort_values("sol")
    y=np.arange(len(pt),0,-1)
    fig,ax=plt.subplots(figsize=(7.1,5.1),layout="constrained")
    for i,k in enumerate(pt.index):
        ax.plot(pt.loc[k,["legacy","sol"]],[y[i]]*2,color="#AAB7BF",lw=1.1,zorder=1)
    for s,(label,c,m) in SCORER.items():
        ax.scatter(pt[s],y,c=c,marker=m,s=30,label=label,zorder=3)
        v=effects.query("snr == '-2' and metric == 'H' and scorer == @s").iloc[0]
        ax.errorbar(v.delta,-0.10 if s=="sol" else 0.21,xerr=[[v.delta-v.ci_low],[v.ci_high-v.delta]],
                    color=c,marker=m,ms=6,capsize=4,lw=1.5,zorder=4)
    ax.axhline(0.6,color=GRID,lw=1)
    ax.axvline(0,color="#708088",lw=0.85)
    ax.set_yticks([0,*y],["Equal-case mean",*(k.replace("day","D").replace("_consultation","-") for k in pt.index)])
    ax.tick_params(axis="y",length=0)
    ax.set_ylim(-0.65,len(y)+2)
    ax.grid(axis="x",color=GRID,lw=0.75)
    ax.set_xlabel("Paired change in H at −2 dB (points)")
    ax.set_title("Consultation-level severity effects",loc="left",fontsize=12,fontweight="semibold")
    ax.legend(loc="upper center",bbox_to_anchor=(0.53,1.0),fontsize=8.5,ncol=2)
    export(fig,folder,"consultation_severity_forest")


def taxonomy(levels,effects,folder):
    fig,axs=plt.subplots(1,2,figsize=(9.1,3.65),layout="constrained")
    series={
        "omissions":("Omissions","#006B6C","o"),
        "contradictions":("Contradictions","#5E508F","s"),
        "unsupported_additions":("Unsupported additions","#9E4A24","^"),
    }
    ax=axs[0]
    for (m,s),shift in zip(series.items(),[-0.08,0,0.08]):
        frame=effects.query("scorer == 'sol' and metric == @m").set_index("snr").loc[NOISY]
        plot_intervals(ax,frame,np.arange(3)+shift,s)
    ax.set_ylabel("Paired change versus clean (errors per extract)")
    ax.set_title("A   Error counts",loc="left",fontsize=11,fontweight="semibold")
    ax.axhline(0,color="#708088",lw=0.85)
    categorical_axis(ax,NOISY)
    ax.legend(loc="upper left",fontsize=8.5)
    ax=axs[1]
    for s,series in SCORER.items():
        frame=levels.query("scorer == @s and metric == 'omission_share'").set_index("snr").loc[ALL]
        plot_intervals(ax,frame.rename(columns={"mean":"delta"}),np.arange(4),series)
    ax.set_ylabel("Omissions as a share of each case’s errors")
    ax.set_title("B   Omission composition",loc="left",fontsize=11,fontweight="semibold")
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.set_ylim(0.585,0.845)
    ax.set_yticks([0.60,0.65,0.70,0.75,0.80])
    categorical_axis(ax,ALL)
    ax.legend(loc="lower left",fontsize=8.5,ncol=2)
    export(fig,folder,"error_taxonomy_and_omission_composition")


def availability_plot(availability,folder):
    fig,ax=plt.subplots(figsize=(7.45,3.35),layout="constrained")
    models=[
        ("anthropic_claude-sonnet-4.6","Claude Sonnet 4.6","#006B6C","o",-0.15),
        ("google_gemini-3.1-pro-preview","Gemini 3.1 Pro","#5E508F","s",0),
        ("openai_gpt-5.2","GPT-5.2","#9E4A24","^",0.15),
    ]
    for k,label,c,m,shift in models:
        r=availability.query("llm == @k").set_index("snr").loc[ALL]
        x=np.arange(4)+shift
        ax.scatter(x,r.yield_pct,color=c,marker=m,label=label,s=28)
        for i,row in enumerate(r.itertuples()):
            if row.unavailable:
                ax.annotate(str(row.unavailable),(x[i],row.yield_pct),xytext=(0,-14),
                            textcoords="offset points",color=c,fontsize=8,ha="center")
    ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.set_ylim(90,102)
    ax.set_yticks(np.arange(90,101,2))
    ax.axhline(100,color="#708088",lw=0.85)
    categorical_axis(ax,ALL)
    ax.set_ylabel("Nonempty extracts (%)")
    ax.set_title("Fact extract availability",loc="left",fontsize=12,fontweight="semibold")
    ax.legend(loc="lower left",fontsize=8.5,ncol=3)
    export(fig,folder,"extract_availability")


def table(path,header,data):
    lines=["% Auto-generated from paired result CSVs. Requires booktabs.",
           "\\begingroup\\small\\setlength{\\tabcolsep}{4pt}",
           "\\begin{tabular}{l"+"r"*(len(header)-1)+"}","\\toprule",
           " & ".join(header)+r" \\","\\midrule"]
    lines.extend(" & ".join(row)+r" \\" for row in data)
    lines.extend(["\\bottomrule","\\end{tabular}","\\endgroup",""])
    path.write_text("\n".join(lines))


def ci(row,factor=1,metric="delta"):
    return "{:.2f} [{:.2f}, {:.2f}]".format(*(row[k]*factor for k in [metric,"ci_low","ci_high"]))


def pc(value):
    return "--" if pd.isna(value) else f"{value:.4f}"


def tex_snr(snr):
    return {"clean":"Clean","13":"$+13$","8":"$+8$","-2":"$-2$"}[snr]


def build_tables(effects,levels,pairs,composition,shares,folder):
    primary=pairs.query("view == 'primary'").set_index("snr")
    data=[]
    for snr in NOISY:
        for m in ["H","S"]:
            r=effects.query("snr == @snr and metric == @m").set_index("scorer")
            d=r.loc["sol"]
            data.append([tex_snr(snr),"$"+m+"$",str(primary.loc[snr,"matched_noisy_rows"]),ci(d),
                         ci(r.loc["legacy"]),ci(r.loc["sol_minus_legacy"]),pc(d.p_exact),pc(d.q_bh)])
    table(folder/"paired_severity.tex",["SNR","Score","Pairs","Sol change","Legacy change","Sol $-$ legacy","$p$","$q$"],data)
    data=[]
    per_level=["wer_pct","coverage_pct","omissions","contradictions","unsupported_additions","high_tier","H","S"]
    for snr in ALL:
        r=levels.query("snr == @snr and scorer == 'sol'").set_index("metric")
        data.append([tex_snr(snr),str(int(r.loc["H","notes"])),*(f"{r.loc[m,'mean']:.2f}" for m in per_level)])
    table(folder/"sol_condition_levels.tex",["SNR","Notes","WER (\\%)","Fact coverage (\\%)",
          "Omit.","Contr.","Unsup.","T1--2","$H$","$S$"],data)
    r=effects.query("snr == '-2' and scorer == 'sol'").set_index("metric")
    data=[]
    for m in ["omissions","contradictions","unsupported_additions","total_errors","high_tier","high_tier_omissions",
              "H_per_100_facts","omissions_per_100_facts","coverage_pct"]:
        row=r.loc[m]
        data.append([LEVELS[m].replace("%","\\%").replace("–","--"),f"{row.clean:.2f}",f"{row.noisy:.2f}",
                     ci(row),pc(row.p_exact),pc(row.q_bh)])
    table(folder/"severe_error_breakdown.tex",["Outcome","Clean","$-2$ dB","Change","$p$","$q$"],data)
    data=[]
    for scorer in SCORER:
        for error,label in [("all","All errors"),("tier_1_2","Tier 1--2")]:
            r=composition.query("snr == '-2' and scorer == @scorer and error_set == @error").iloc[0]
            s=shares.query("snr == '-2' and scorer == @scorer and error_set == @error").iloc[0]
            data.append([SCORER[scorer][0],label,f"{r.mean_clean_share*100:.1f}",f"{r.mean_noisy_share*100:.1f}",
                         ci(r,100,"mean"),ci(s,100,"share")])
    table(folder/"severe_omission_composition.tex",["Scorer","Error set","Clean (\\%)","$-2$ dB (\\%)",
          "Change (pp)","Share of added errors (\\%)"],data)


def build_audit_tables(audit, folder):
    graders = ["GPT-6.2 Sol", "Claude Opus 4.6"]
    contrasts = pd.read_csv(audit / "paired_noise_contrasts.csv", dtype={"noise_snr_db": str})
    weighted = contrasts.query("metric == 'harm_weighted'").set_index(["noise_snr_db", "comparison"])
    paired_rows = []
    for snr in NOISY:
        estimates = weighted.loc[snr].loc[["Adjudicated physicians", *graders]]
        intervals = [f"{r.mean_paired_change:.2f} [{r.ci95_low:.2f}, {r.ci95_high:.2f}]"
                     for r in estimates.itertuples()]
        paired_rows.append([tex_snr(snr), str(estimates.paired_extracts.iloc[0]), *intervals])
    table(folder / "independent-H.tex", ["SNR (dB)", "Pairs", "Physicians", *graders], paired_rows)

    detection = pd.read_csv(audit / "class_counts_and_detection.csv").set_index(["error_class", "model"])
    classes = {"omission": "Omission", "contradiction": "Contradiction",
               "unsupported_addition": "Unsupported addition", "any_error": "All errors",
               "tier_1_or_2": "Tier 1 or 2"}
    detection_rows = []
    for key, label in classes.items():
        rows = detection.loc[key].loc[graders]
        detection_rows.append([label, str(rows.physician_event_count.iloc[0]),
                               *rows.automated_event_count.astype(str),
                               *(f"{value:.1%}".replace("%", r"\%") for value in rows.observed_extract_agreement)])
    table(folder / "physician-detection.tex",
          ["Error class", "Phys. events", "Sol events", "Claude events", "Sol agree.", "Claude agree."],
          detection_rows)

    tiers = pd.read_csv(audit / "joint_tier_agreement.csv").set_index("model").loc[graders]
    tier_rows = [[model, f"{r.jointly_graded_matched_errors:.0f}", f"{r.exact_tier_count:.0f}",
                  f"{r.within_one_tier_count:.0f}", f"{r.quadratic_weighted_kappa:.3f}"]
                 for model, r in tiers.iterrows()]
    table(folder / "physician-tiers.tex",
          ["Grader", "Matched errors", "Exact tier", "Within one tier", r"Weighted $\kappa$"],
          tier_rows)


def run(directory, output):
    plots,tables=output/"figures",output/"tables"
    plots.mkdir(parents=True, exist_ok=True)
    tables.mkdir(exist_ok=True)

    def read(name):
        return pd.read_csv(directory/f"{name}.csv",dtype={"snr":str})

    effects=read("paired_effects").query("view == 'primary'")
    levels=read("condition_levels")
    style()
    severity(effects,plots)
    forest(read("consultation_effects"),effects,plots)
    taxonomy(levels,effects,plots)
    availability_plot(read("extract_availability_by_scribe"),plots)
    build_tables(effects,levels,read("pair_coverage"),read("omission_composition"),
                 read("share_of_added_errors"),tables)
    build_audit_tables(Path(__file__).resolve().parent / "physician_audit", tables)
    print(f"Exported {len(list(plots.glob('*.pdf')))} figures (PDF, SVG, PNG) and {len(list(tables.glob('*.tex')))} LaTeX tables.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    p.add_argument("--directory", type=Path, default=root / "paired_results")
    p.add_argument("--output", type=Path, default=root / "generated")
    args = p.parse_args()
    run(args.directory, args.output)
