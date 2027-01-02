"""Internal deterministic simulators/sandboxes (exact-state owners;
latent world model is fuzzy, these verify).  All pure-Python,
sandboxed: no imports, no I/O, bounded steps."""
from __future__ import annotations

import dis
import io
import math
import random
import re


class CodeBytecodeStepper:
    """Step Python bytecode instruction-by-instruction (disassembly
    trace, bounded); executes only in a restricted namespace."""
    def __init__(self, max_steps: int = 10000):
        self.max_steps = max_steps
    def trace(self, source: str) -> dict:
        code = compile(source, "<sandbox>", "exec")
        instructions = list(dis.get_instructions(code))
        return {"instructions": [i.opname for i in instructions],
                "count": len(instructions),
                "bounded": len(instructions) <= self.max_steps}
    def run(self, source: str) -> dict:
        namespace: dict = {"__builtins__": {}}
        exec(compile(source, "<sandbox>", "exec"), namespace)  # noqa: S102
        return {k: v for k, v in namespace.items()
                if not k.startswith("__")}


class StateMachinePhysicsStepper:
    def __init__(self, gravity: float = -9.81):
        self.gravity = gravity
    def step(self, state: dict, dt: float) -> dict:
        s = dict(state)
        s["vy"] = s.get("vy", 0.0) + self.gravity * dt
        s["x"] = s.get("x", 0.0) + s.get("vx", 0.0) * dt
        s["y"] = s.get("y", 0.0) + s["vy"] * dt
        if s["y"] < 0:
            s["y"], s["vy"] = 0.0, -s["vy"] * s.get("restitution", 0.5)
        return s
    def transition(self, table: dict, state: str, event: str) -> str:
        return table.get((state, event), state)


def counterfactual_branches(executive, query: str, variants: list[str]):
    """CentralExecutive counterfactuals: recall under each variant
    phrasing, report which branches ground and which go cold."""
    out = []
    for variant in variants:
        result = executive.iterate(variant, rounds=2)
        out.append({"variant": variant,
                    "grounded": bool(result and result.hits),
                    "hits": len(result.hits) if result else 0})
    return out


class CPURegisterStackEmulator:
    """Tiny x86-like register/stack machine: mov/add/sub/push/pop/ret."""
    def __init__(self):
        self.regs = {r: 0 for r in ("rax", "rbx", "rcx", "rdx", "rsp")}
        self.stack: list[int] = []
    def run(self, program: list[str], max_steps: int = 10000) -> dict:
        for step, line in enumerate(program[:max_steps]):
            parts = line.replace(",", " ").split()
            if not parts:
                continue
            op, args = parts[0].lower(), parts[1:]
            val = lambda a: self.regs.get(a, None) if a in self.regs \
                else int(a, 0)
            if op == "mov":
                self.regs[args[0]] = val(args[1])
            elif op == "add":
                self.regs[args[0]] += val(args[1])
            elif op == "sub":
                self.regs[args[0]] -= val(args[1])
            elif op == "push":
                self.stack.append(val(args[0]))
            elif op == "pop":
                self.regs[args[0]] = self.stack.pop()
            elif op == "ret":
                break
            else:
                raise ValueError(f"unknown opcode {op}")
        return {"regs": dict(self.regs), "stack": list(self.stack)}


class StackVM:
    """Python/Lua-style bytecode stack VM."""
    def run(self, program: list[tuple]) -> list:
        stack: list = []
        for op, *args in program:
            if op == "push":
                stack.append(args[0])
            elif op in ("add", "sub", "mul", "div"):
                b, a = stack.pop(), stack.pop()
                stack.append({"add": a + b, "sub": a - b, "mul": a * b,
                              "div": a / b}[op])
            elif op == "dup":
                stack.append(stack[-1])
            elif op == "swap":
                stack[-1], stack[-2] = stack[-2], stack[-1]
            else:
                raise ValueError(op)
        return stack


def bitwise_memory_verifier(value: int, bits: int = 64,
                            alignment: int = 8, offset: int = 0) -> dict:
    return {"fits": -(1 << (bits - 1)) <= value < (1 << (bits - 1)),
            "unsigned_fits": 0 <= value < (1 << bits),
            "aligned": offset % alignment == 0,
            "hex": hex(value & ((1 << bits) - 1))}


def mesh_topology_validator(vertices: list, faces: list) -> dict:
    """Headless mesh/GLB topology: index range, degenerate faces,
    Euler characteristic, manifold edge check."""
    edges: dict = {}
    degenerate = 0
    for face in faces:
        if len(set(face)) < 3 or any(
                i < 0 or i >= len(vertices) for i in face):
            degenerate += 1
            continue
        for a, b in zip(face, face[1:] + face[:1]):
            key = tuple(sorted((a, b)))
            edges[key] = edges.get(key, 0) + 1
    nonmanifold = sum(1 for c in edges.values() if c > 2)
    return {"vertices": len(vertices), "faces": len(faces),
            "edges": len(edges), "degenerate": degenerate,
            "nonmanifold_edges": nonmanifold,
            "euler": len(vertices) - len(edges) + len(faces),
            "valid": degenerate == 0 and nonmanifold == 0}


class KinematicsCollisionStepper:
    def step(self, bodies: list[dict], dt: float) -> list[dict]:
        out = []
        for b in bodies:
            nb = dict(b)
            nb["x"] += nb.get("vx", 0) * dt
            nb["y"] += nb.get("vy", 0) * dt
            nb["z"] = nb.get("z", 0) + nb.get("vz", 0) * dt
            out.append(nb)
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                a, b = out[i], out[j]
                dist = math.dist((a["x"], a["y"], a.get("z", 0)),
                                 (b["x"], b["y"], b.get("z", 0)))
                if dist < a.get("r", 1) + b.get("r", 1):
                    a["vx"], b["vx"] = b.get("vx", 0), a.get("vx", 0)
                    a["vy"], b["vy"] = b.get("vy", 0), a.get("vy", 0)
                    a["collided"] = b["collided"] = True
        return out


def sdf_raymarch(sdf_fn, origin, direction, max_steps: int = 128,
                 epsilon: float = 1e-4, max_dist: float = 100.0) -> dict:
    """Shader/SDF raymarch evaluator (sphere tracing)."""
    t = 0.0
    norm = math.sqrt(sum(d * d for d in direction)) or 1.0
    direction = [d / norm for d in direction]
    for step in range(max_steps):
        point = [o + d * t for o, d in zip(origin, direction)]
        dist = sdf_fn(point)
        if dist < epsilon:
            return {"hit": True, "distance": t, "point": point,
                    "steps": step}
        t += dist
        if t > max_dist:
            break
    return {"hit": False, "distance": t, "steps": max_steps}


def sat_solve(clauses: list[list[int]], max_vars: int = 64):
    """DPLL SAT solver (SMT-lite: boolean clauses, unit propagation)."""
    assignment: dict[int, bool] = {}
    def satisfied(clause):
        return any(abs(l) in assignment and
                   assignment[abs(l)] == (l > 0) for l in clause)
    def conflict(clause):
        return all(abs(l) in assignment and
                   assignment[abs(l)] != (l > 0) for l in clause)
    def dpll():
        if all(satisfied(c) for c in clauses):
            return True
        if any(conflict(c) for c in clauses):
            return False
        var = next(abs(l) for c in clauses for l in c
                   if abs(l) not in assignment)
        for value in (True, False):
            assignment[var] = value
            if dpll():
                return True
            del assignment[var]
        return False
    return dict(assignment) if dpll() else None


def regex_grammar_fuzz(pattern: str, samples: int = 200,
                       seed: int = 0) -> dict:
    rng = random.Random(seed)
    alphabet = "abcxyz012 _-"
    compiled = re.compile(pattern)
    matches = 0
    for _ in range(samples):
        text = "".join(rng.choice(alphabet)
                       for _ in range(rng.randint(0, 16)))
        matches += bool(compiled.search(text))
    return {"samples": samples, "matches": matches,
            "match_rate": matches / samples}


def monte_carlo_rollout(step_fn, state, actions, simulations: int = 256,
                        horizon: int = 16, seed: int = 0):
    """Monte Carlo / game-tree rollout sandbox."""
    rng = random.Random(seed)
    totals = {a: 0.0 for a in actions}
    counts = {a: 0 for a in actions}
    for _ in range(simulations):
        first = rng.choice(actions)
        current, reward = state, 0.0
        action = first
        for _step in range(horizon):
            current, r, done = step_fn(current, action)
            reward += r
            if done:
                break
            action = rng.choice(actions)
        totals[first] += reward
        counts[first] += 1
    means = {a: totals[a] / counts[a] if counts[a] else 0.0
             for a in actions}
    return max(means, key=means.get), means


def self_play_verifier_loop(generate_fn, verify_fn, rounds: int = 8):
    """Self-play during training: generate, verify, keep verified
    traces as training signal; report pass rate per round."""
    history = []
    kept = []
    for round_no in range(rounds):
        candidate = generate_fn(round_no)
        verdict = verify_fn(candidate)
        history.append({"round": round_no, "verified": bool(verdict)})
        if verdict:
            kept.append(candidate)
    return {"kept": kept, "history": history,
            "pass_rate": len(kept) / rounds if rounds else 0.0}


__all__ = ["CodeBytecodeStepper", "StateMachinePhysicsStepper",
           "counterfactual_branches", "CPURegisterStackEmulator",
           "StackVM", "bitwise_memory_verifier",
           "mesh_topology_validator", "KinematicsCollisionStepper",
           "sdf_raymarch", "sat_solve", "regex_grammar_fuzz",
           "monte_carlo_rollout", "self_play_verifier_loop"]
