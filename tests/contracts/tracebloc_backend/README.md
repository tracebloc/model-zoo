# Vendored contract: `model_type_choices.v1.json`

The complete `model_type` vocabulary the platform accepts, across **all** task
types: the choices of the `model_type` field on `Experiment`, and whether it
stores a blank.

- **Upstream:** `backend` — `contracts/shared_enums.v1.json`, `enums.model_type`,
  the file the backend publishes for its consumers and holds to the field.
- **Only these fields are copied:** each value's id and label, the sorted ids,
  and `blank_allowed`. The rest of the published file is internal to the
  platform, and this repository is public.
- **Pinned ref:** `generated_from` in the JSON: the producer commit, its branch,
  the blob sha of each source file there, and the digest of the derived fields.
- **Why it exists:** `model_type` is a Django `ChoiceField`. A value outside the
  choice set is refused at experiment creation with a **400, before the model
  file is looked at** — and nothing in that error names the template as the
  cause. Three keypoint templates shipped `model_type = "transformer"`, which
  was never a member, so each was unusable as shipped with no hint why
  (internal ref).

`tests/test_zoo_model_type_contract.py` reads this file — it needs no network
and no Django. It asserts every template's declared `model_type` is storable.

## This is a SUPERSET, not a routing vocabulary

Membership here means **storable**, not well-routed for a given category. Two
narrower vocabularies sit underneath it and are checked separately:

| scope | vocabulary | checked by |
|---|---|---|
| all task types (storable) | this file, 16 values | `tests/test_zoo_model_type_contract.py` |
| object detection (routable) | `../tracebloc_engine/object_detection_families.v2.json`, 3 values | `tests/test_od_model_type_contract.py` |
| keypoint detection (routable) | `{rcnn, heatmap}` special-cased, everything else → direct regression | the engine's `_infer_model_type`; no vendored schema published |

So an OD template must satisfy **both** this file and the engine schema, and the
OD schema's accepted set is a subset of this one. A test asserts that
containment, so a backend narrowing that stranded an OD value would be caught
here rather than at run time.

## `""` is accepted, and that is not the same as "safe"

The field is `blank=True` / `null=True` and
`ExperimentSerializer.validate_model_type` coerces a falsy value to `default`,
so an empty declaration is stored rather than refused — which is why most zoo
templates declare `""`. That is a statement about the **backend** only. The
engine's keypoint `_infer_model_type` falls an empty value through to a final
`RCNN_FAMILY` fallback, so `""` will mis-route a keypoint model that is not an
R-CNN. Declare the family explicitly there.

## Refreshing this copy

The copies in this directory are written by `tools/contract_copies.py`; how
they are held, and how to refresh them, is in that module's docstring and in
[the drift section below](#how-these-copies-are-held). Never hand-edit a
contract field: the offline check fails on a field that disagrees with
`generated_from.fields_sha256`.

Narrowing the set is a **breaking** change for this repo (a value a template
still declares stops being storable): reconcile any template declaration the
refresh strands in the same pull request.

---

# Vendored contract: `framework_choices.v1.json`

The `framework` vocabulary the platform accepts: the choices of the `framework`
field on `Experiment`, which stores no blank.

- **Upstream:** `backend` — `contracts/shared_enums.v1.json`, `enums.framework`,
  copied the same way as `model_type` above, from the same file.
- **Why it exists:** a value outside the set is refused at experiment creation
  with a 400, before the model file is looked at.

`tests/test_zoo_framework_contract.py` reads this file. It asserts every
template's declared `framework` is storable, and that every framework this
repository's CI runs (`FRAMEWORK_IMPORT_NAME` in `tests/test_model_contract.py`)
is one too. Narrowing the set is breaking here as for `model_type`.

---

# Vendored contract: `upload_import_allowlist.v1.json`

What an uploaded model file may import: the `import_allowlist` block of the backend's published
upload-scan contract (Bandit plugin TBT001).

- **Upstream:** `backend` — `contracts/upload_scan.v1.json`, generated from the scan's own constants
  and tested against them there. Only these fields are copied: `packages` (as
  `allowed_top_level_packages`) and `member_restricted` (as `admitted_members`).
- **Pinned ref:** `generated_from` in the JSON, as above.
- **Why it exists:** the scan refuses an upload whose file imports any other top-level name,
  **standard library included**. `from subprocess import run` or `import os` is enough. Nothing in
  this repo checked it, so templates importing names outside the list shipped and could not be
  uploaded.

`tests/test_upload_import_allowlist.py` reads this file. It is stdlib only and runs in every CI
framework job. Some packages are admitted member by member: `admitted_members` lists the members
the scan admits of each, and the test refuses any other member a template imports or reaches.

---

# Vendored contract: `hub_loader_refusal.v1.json`

The names the backend's upload scan refuses an uploaded model file for reaching as a hub or URL
loader: the `hub_loader_refusal` block of the same published file.

- **Upstream:** `backend` — `contracts/upload_scan.v1.json`. Only its name tables are copied:
  `method_names`, `calls`, `call_prefixes`, `fetch_sink_names`, `getattr_sink_names`,
  `getattr_receiver_roots` and `library_loader_names`.
- **Not copied:** the pretrained-factory entries. Whether a factory call fetches depends on its
  arguments (`weights=` on a detection box coder is not a checkpoint), and the scan's argument
  logic is not published. The zoo's own guards cover that ground:
  `tests/test_model_contract.py::test_no_runtime_hub_fetch_patterns`,
  `tests/test_zoo_backbone_weights_explicit.py` and the offline door in `tests/conftest.py`.

`tests/test_upload_scan_hub_refusal.py` reads this file and holds every template to it.

## How these copies are held

- **On every pull request, offline**: `tests/test_contract_copies_held.py` (in the required
  `category-contract` check) holds each copy to the producer commit, source blobs and field digest
  its `generated_from` records.
- **Weekly, against the producer**: `.github/workflows/contract-drift.yml` re-derives the copies on
  this repo's `develop`, `staging` and `main` from the producer's branch of the same name. So the
  copy that reaches `main` must equal the producer's `main`, which is what prod runs.
  It is required nowhere and opens one issue when a leg disagrees.

Refresh from the producer branch, then reconcile the templates in the same pull request:

```bash
python3 tools/contract_copies.py --ref develop                 # what differs
python3 tools/contract_copies.py --write --ref develop --only tracebloc_backend/upload_import_allowlist.v1.json \
  --only tracebloc_backend/hub_loader_refusal.v1.json
```
