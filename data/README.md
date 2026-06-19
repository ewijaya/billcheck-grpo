# data/ is git-ignored. CMS tables + generated bills live here on the AWS box.
# See docs/DATASETS.md for what to download.
#
# Populate the CMS rule tables with:
#     python scripts/download_cms_tables.py
#
# It scrapes the CMS landing pages for the *current quarter* and writes:
#     data/cms/ncci_ptp/   NCCI PTP edits  (Practitioner ccipra + Hospital Outpatient ccioph, f1-f4)
#     data/cms/mue/        MUE tables       (Practitioner / Outpatient Hospital / DME)
#     data/cms/hcpcs2/     HCPCS Level II   (alpha-numeric code set + free CMS descriptors)
#
# NOTE: the NCCI PTP files are AMA-licensed (downloaded via CMS's AMA click-through) and the
# CMS .xlsx sheets carry an AMA copyright banner. Keep them LOCAL ONLY — never commit (data/ is
# git-ignored by construction). The reward engine consumes code NUMBERS only (see docs/LICENSING.md).
