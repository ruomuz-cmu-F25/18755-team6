"""Package the final paper, editable source, and code/documentation submission.

Only named source/evidence roots are included. No large training checkpoints, original large BTS
archives, .git internals, caches, tokens or machine-local runtime bundles enter the
archive. Existing source and experimental artifacts are read, never rewritten.
"""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import platform
import shutil
import sys
from zipfile import ZIP_DEFLATED,ZipFile
from build_three_domain_evidence import extract

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"deliverables/final_submission_main"
REPORT=ROOT/"report/final"


def sha(path):
    """Return the SHA-256 hex digest of a file's exact bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_file(files,path):
    """Add an existing file inside the project to the archive set; reject paths outside ROOT."""
    path=Path(path)
    resolved=path.resolve()
    if not resolved.is_relative_to(ROOT.resolve()):raise ValueError("Outside project: "+str(path))
    if not path.is_file():raise FileNotFoundError(path)
    files.add(path)


def main():
    """Build deliverables/final_submission_main/.

    Outputs: team_6_final_report.pdf (copied from .codex-build/final_report, which
    must already exist from a local LaTeX build), team_6_final_report_source.zip,
    team_6_project_code.zip (source, tests, configs, docs, result records and the
    small frozen weights needed for verification), code_manifest.json with a hash
    per archived file, and START_HERE.txt. Every archived member is re-read and
    hash-checked after writing.
    """
    evidence=extract(ROOT)
    OUT.mkdir(parents=True,exist_ok=True)
    pdf=ROOT/".codex-build/final_report/main.pdf"
    shutil.copyfile(pdf,OUT/"team_6_final_report.pdf")
    shutil.copyfile(ROOT/".codex-build/final_report/main.bbl",REPORT/"main.bbl")
    source_files=[p for p in REPORT.rglob("*") if p.is_file() and p.suffix in (".tex",".bib",".bbl",".cls",".pdf",".txt",".json")]
    with ZipFile(OUT/"team_6_final_report_source.zip","w",ZIP_DEFLATED,compresslevel=9) as archive:
        for p in sorted(source_files):archive.write(p,p.relative_to(REPORT))
    env=dict(python=sys.version,platform=platform.platform(),packages={name:importlib.metadata.version(name) for name in ["numpy","pandas","networkx","matplotlib","scipy","torch","openpyxl","pytest","psutil","threadpoolctl"]})
    (OUT/"environment_tested.json").write_text(json.dumps(env,indent=2),encoding="utf-8")
    files=set()
    for dirname,extensions in [("src",{'.py'}),("scripts",{'.py','.mjs','.ps1','.js','.sh'}),("tests",{'.py'}),("configs",{'.json'}),("docs",{'.txt','.md'})]:
        for p in (ROOT/dirname).rglob("*"):
            if p.is_file() and p.suffix in extensions and not any(part in ("__pycache__",".pytest_cache") for part in p.parts):add_file(files,p)
    for name in ["README.md","README_SUBMISSION.txt","pyproject.toml","requirements.txt","requirements-transfer.txt",".gitattributes",".gitignore","data/SOURCES.md","report/IEEEtran.cls"]:
        add_file(files,ROOT/name.replace(chr(92),"/"))
    for p in source_files:add_file(files,p)
    for name in evidence["source_sha256"]:add_file(files,ROOT/name.replace(chr(92),"/"))
    operational=ROOT/"outputs/conditional_recovery_memoryfix_v2/study"
    add_file(files,operational/"VALIDATION_COMPLETE.json")
    # Nine lightweight frozen weights are necessary for the strict empirical gate.
    # Keep that gate unchanged rather than weaken it for the submitted archive.
    frozen=json.loads((operational/"FROZEN_SELECTION.json").read_text(encoding="utf-8"))
    for name,digest in frozen["checkpoints"].items():
        weight=operational/"models"/name/"best.npz"
        if sha(weight)!=digest:raise ValueError("Operational frozen weight changed")
        add_file(files,weight)
        add_file(files,weight.parent/"TRAINING_COMPLETE.json")

    results=ROOT/"deliverables/three_domain_results"
    seal=json.loads((results/"SYNTHESIS_COMPLETE.json").read_text(encoding="utf-8"))
    for name in [*seal["output_sha256"],"SYNTHESIS_COMPLETE.json"]:add_file(files,results/name)
    # Complete controlled corridor records and its six original frozen weights.
    corridor=ROOT/"outputs/freight_corridor_v1"
    for q in corridor.iterdir():
        if q.is_file() and q.suffix in (".csv",".json"):add_file(files,q)
    cp=json.loads((corridor/"protocol.json").read_text(encoding="utf-8"))
    for name in cp["frozen_weight_sha256"]:
        q=ROOT/name.replace(chr(92),"/");add_file(files,q);add_file(files,q.parent/"TRAINING_COMPLETE.json")
    for q in (ROOT/"deliverables/freight_corridor").iterdir():
        if q.is_file():add_file(files,q)
    # Independent airline summaries and raw tests preserve paired comparisons.
    for name in ["test_by_seed.csv","test_summary.csv","test_results.csv","test_paired.csv","protocol.json","TEST_COMPLETE.json","FROZEN_SELECTION.json"]:
        add_file(files,ROOT/"outputs/conditional_recovery_memoryfix_v2/study"/name)
    for name in ["data/processed/routes.csv","data/processed/tfl/tube_edges.csv","data/processed/2025_q2/t100_route_capacity.csv","data/processed/2025_q2/operational_date_split.json"]:
        add_file(files,ROOT/name.replace(chr(92),"/"))
    for name in ["README.md","LICENSE","download_manifest.json","validation.json"]:
        add_file(files,ROOT/"data/raw/freight_glsn_2018"/name)
    # These completion markers document finished original runs, not checkpoint files.
    for parent,names in [("outputs/final_study_v2/transfer",["COMPLETED.json"]),("outputs/freight_transfer_v1",["FROZEN_COMPLETE.json","FREIGHT_TRAIN_COMPLETE.json","REVERSE_COMPLETE.json","training_runtime_protocol.json"]),("outputs/unified_capacity_v1",["TEST_COMPLETE.json"]),("outputs/final_study_v2/cascade",["COMPLETED.json"])]:
        for name in names:
            p=ROOT/parent/name
            if p.is_file():add_file(files,p)
    manifest={str(p.relative_to(ROOT)).replace(chr(92),'/'):sha(p) for p in sorted(files)}
    (OUT/"code_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    zip_path=OUT/"team_6_project_code.zip"
    with ZipFile(zip_path,"w",ZIP_DEFLATED,compresslevel=9) as archive:
        for p in sorted(files):archive.write(p,"team_6_project_code/"+str(p.relative_to(ROOT)).replace(chr(92),'/'))
        archive.write(ROOT/"README_SUBMISSION.txt","team_6_project_code/README.txt")
        archive.write(OUT/"environment_tested.json","team_6_project_code/environment_tested.json")
        archive.write(OUT/"code_manifest.json","team_6_project_code/SUBMISSION_MANIFEST.json")
    with ZipFile(zip_path) as archive:
        assert archive.testzip() is None
        for name,digest in manifest.items():
            assert hashlib.sha256(archive.read("team_6_project_code/"+name)).hexdigest()==digest,name
    (OUT/"START_HERE.txt").write_text("""TEAM 6 FINAL SUBMISSION

Submit team_6_final_report.pdf as the final IEEE report (see final_review.json for verified page count).
Submit team_6_project_code.zip as the source code/documentation archive.
team_6_final_report_source.zip is the editable LaTeX project for your own edits.

Code ZIP: start with team_6_project_code/README.txt. It contains installation,
parameter meanings/allowed values, algorithm map, result regeneration and full
training instructions. No new training is started by result regeneration.

The report source is also at report/final/main.tex in the original project.
Compile with pdfLaTeX and BibTeX, or upload the source ZIP to Overleaf.
Large original BTS data and full training states are not bundled. Nine small
airline frozen weights support strict evidence verification; six common-capacity
weights support the controlled freight case. Exact completed
result records and small graph/derived inputs support numerical reproduction.

Core contribution: frozen topology routing transfer across three networks.
Added controlled freight corridor: 360 cases, 4320 policy units, assumed prices/
durations/capacities, conditional rail availability and unchanged frozen models.
Capacity, cascades and timetable recovery are separate studies. Large measured
multimodal routing and unseen same-type network tests remain future extensions.
""",encoding="utf-8")
    release={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name not in ("package_hashes.json","final_review.json")}
    (OUT/"package_hashes.json").write_text(json.dumps(release,indent=2),encoding="utf-8")
    print("PACKAGED",len(files),"code/evidence/source files; code ZIP MB",round(zip_path.stat().st_size/1024**2,2))

if __name__=="__main__":main()
