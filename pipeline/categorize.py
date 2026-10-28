#!/usr/bin/env python3
"""Tag a paper with physical-AI research fields. Stdlib only.

Deterministic keyword rules over title + abstract + arXiv categories
(design §2.7). Scripts tag, Claude never does: the same paper and the same
TAXONOMY always give the same tags, so nothing is stored — select.py tags
every paper again on each run.

Scoring, per field: 3 points for each rule pattern found in the title, 1 for
each pattern found in the abstract, 1 if the paper carries one of the field's
arXiv categories. A field with 2+ points is a tag (one passing mention in the
abstract is not enough). The primary tag is the highest score; ties go to
the earlier field in TAXONOMY. A paper with no tag gets "other".
"""

import re

# (key, name, patterns, arXiv categories). Patterns are lowercase regexes.
# Change a rule here and every page follows on the next select.py run.
TAXONOMY = [
    ("manipulation", "Manipulation & grasping", [
        r"manipulat", r"grasp", r"gripper", r"dexter", r"pick[- ]and[- ]place", r"in-hand", r"bimanual",
        r"end[- ]effector", r"deformable", r"cloth", r"articulated object", r"contact-rich", r"insertion",
        r"assembly", r"robot(ic)? arms?", r"reorient",
    ], []),
    ("locomotion", "Locomotion & humanoids", [
        r"locomot", r"humanoid", r"quadruped", r"legged", r"biped", r"whole[- ]body", r"\bgait",
        r"walking", r"parkour", r"loco-manipulation",
    ], []),
    ("navigation", "Navigation & mobile robots", [
        r"navigat", r"mobile robot", r"\bslam\b", r"odometry", r"obstacle avoidance", r"\bvln\b", r"wheeled",
        r"exploration of (unknown|the environment)",
    ], []),
    ("vla", "VLA & foundation policies", [
        r"vision[- ]language[- ]action", r"\bvlas?\b", r"foundation models?", r"generalist (robot )?polic",
        r"vision[- ]language models?", r"\bvlms?\b", r"large language models?", r"\bllms?\b",
        r"cross-embodiment", r"openvla", r"\bπ0", r"\bpi0", r"action tokeni",
        r"multimodal (foundation|large language) models?",
    ], []),
    ("learning", "Imitation & reinforcement learning", [
        r"imitat", r"behaviou?r(al)? cloning", r"reinforcement learning", r"\brl\b", r"demonstrations?",
        r"diffusion polic", r"flow[- ]matching", r"\bpolic(y|ies)\b", r"policy learning", r"reward",
        r"policy optimization", r"continual (robot )?learning",
    ], ["cs.LG"]),
    ("world-models", "World models & video prediction", [
        r"world[- ](action[- ])?models?", r"\bwams?\b", r"video prediction", r"video generation", r"video diffusion",
        r"future frames?", r"dynamics models?", r"latent dynamics",
    ], []),
    ("perception", "Perception & 3D scenes", [
        r"percept", r"point clouds?", r"segmentation", r"detection", r"pose estimation", r"depth estimation",
        r"scene understanding", r"gaussian splatting", r"\b3dgs\b", r"\bnerf", r"radiance field", r"reconstruct",
        r"occupancy", r"\btracking\b", r"\b3d (scene|object|representation|perception|detection)",
    ], ["cs.CV"]),
    ("sim", "Simulation, sim-to-real & data", [
        r"simulat", r"sim[- ]?to[- ]?real", r"sim2real", r"real[- ]to[- ]sim", r"synthetic data",
        r"data generation", r"domain randomi", r"digital twin", r"physics engine", r"procedural",
        r"isaac", r"mujoco",
    ], []),
    ("hardware", "Hardware, tactile & sensing", [
        r"tactile", r"haptic", r"\bsensors?\b", r"sensing", r"actuat", r"soft robot", r"hardware",
        r"mechanical design", r"mechanism", r"continuum robot", r"exoskeleton", r"prosthe", r"force sens",
        r"pneumatic", r"tendon", r"compliant",
    ], []),
    ("planning", "Planning, control & safety", [
        r"motion planning", r"path planning", r"trajectory (optimization|planning)", r"task and motion planning",
        r"\btamp\b", r"model predictive control", r"\bmpc\b", r"controller", r"optimal control", r"\bsafe",
        r"collision", r"control barrier", r"lyapunov", r"reachab", r"formal verification", r"stabili",
        r"task planning", r"closed-loop control", r"(feedback|adaptive|robust) control", r"control architecture",
        r"\blqr\b",
    ], ["eess.SY", "math.OC"]),
    ("hri", "HRI & teleoperation", [
        r"human[- ](agent[- ])?robot", r"teaming", r"teleoperat", r"\bhri\b", r"user study", r"participants", r"shared autonomy",
        r"social robot", r"assistive", r"virtual reality", r"\bvr\b", r"augmented reality", r"gesture",
        r"human partner",
    ], ["cs.HC"]),
    ("datasets", "Datasets & benchmarks", [
        r"\b(dataset|benchmark)s?\b",
        r"(introduce|present|release|propose|contribute|construct|curate|collect|build|create)\w*\s+(a|an)\s+"
        r"([\w-]+\s+){0,4}(dataset|benchmark|suite)",
    ], []),
    ("other", "Other: driving, aerial, field, medical", [
        r"autonomous driving", r"self-driving", r"autonomous vehicles?", r"\bdriving\b", r"aerial", r"drones?\b",
        r"\buavs?\b", r"quadrotor", r"underwater", r"marine", r"surg", r"medical", r"clinical", r"agricultur",
        r"\bcrops?\b", r"planetary", r"\bspace robot", r"forest", r"construction site", r"endoscop",
        r"gastro", r"aircraft", r"fixed-wing", r"maritime", r"vessels?\b", r"\bships?\b", r"\busvs?\b",
    ], []),
]

NAMES = {key: name for key, name, _, _ in TAXONOMY}
_RULES = [(key, [re.compile(p) for p in pats], set(cats)) for key, _, pats, cats in TAXONOMY]


def categorize(paper):
    """Return (tags, primary): tag keys, primary first, then TAXONOMY order."""
    title = paper.get("title", "").lower()
    abstract = paper.get("abstract", "").lower()
    cats = set(paper.get("categories") or [])
    scores = {}
    for key, pats, field_cats in _RULES:
        score = sum(3 * bool(p.search(title)) + bool(p.search(abstract)) for p in pats)
        score += bool(cats & field_cats)
        if score >= 2:
            scores[key] = score
    if not scores:
        return ["other"], "other"
    order = list(NAMES)
    primary = max(scores, key=lambda k: (scores[k], -order.index(k)))
    return [primary] + [k for k in order if k in scores and k != primary], primary
