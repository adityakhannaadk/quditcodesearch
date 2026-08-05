# -*- coding: utf-8 -*-

"""
Searching for Qudit BB codes using graph coverings

"""
# TODO: (in order)
# -> Build search and check how to parallelise
# -> Write MIP implementation with Cuda CuOpt
# -> Fix BP issues

import os
import csv
import time
import random
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
import networkx as nx
import galois
import argparse

try:
    from .graph import graph_connectivity
    from .mipdistance import distance_test_qudit
    from .helpers import print_as_polynomial, to_array
    from .logical import qudit_css_code, get_bicycle_code
    from .cudamipdistance import heuristic_distance_test_qudit
    from .qudit_bposd import quditBPOSD
    import prune
except ImportError:  # pragma: no cover - fallback for running the file directly
    from graph import graph_connectivity
    from mipdistance import distance_test_qudit
    from helpers import print_as_polynomial, to_array
    from logical import qudit_css_code, get_bicycle_code
    from qudit_bposd import quditBPOSD
    from cudamipdistance import heuristic_distance_test_qudit
    import prune

gamma1, gamma2, delta1, delta2=(1, 1, 1, -1)


def append_code_to_csv(code_dict, csv_path="found_codes.csv"):
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        polynomial_A = print_as_polynomial(code_dict["factorA"], code_dict["A"], "A")
        polynomial_B = print_as_polynomial(code_dict["factorB"], code_dict["B"], "B")
        writer.writerow([code_dict["final_depiction"], polynomial_A, polynomial_B])


def evaluate_code_candidate(candidate):
    A_mod, B_mod = candidate
    code_dict = {
        "ell": ell_mod,
        "m": m_mod,
        "A": A_mod,
        "B": B_mod,
        "qudit": qudit,
        "factorA": factorA,
        "factorB": factorB,
        "gamma1": gamma1,
        "gamma2": gamma2,
        "delta1": delta1,
        "delta2": delta2,
        "final_depiction": None,
    }

    Hx, Hz = get_bicycle_code(code_dict)
    n, K, HZ, HX, lz, lx = qudit_css_code(qudit, to_array(Hx), to_array(Hz))

    Tconn = graph_connectivity(Hx, Hz, HX, HZ)
    if not Tconn:
        return None

    if K == 0:
        print("K=0!")
        return None


    lx = np.array(lx, dtype=np.int8)
    lz = np.array(lz, dtype=np.int8)

    distance_list_x = []
    for i in range(K):
        print(f"Getting heuristic distance for i={i}")
        w1 = heuristic_distance_test_qudit(HZ, lx[i, :], qudit)
        if w1 <= base_d:
            print("Heuristic distance is too small, continuing..")
            return None
    for i in range(K):
        print(f"Getting distance for i={i}")
        w = distance_test_qudit(HZ, lz[i, :], qudit)
        if w <= base_d:
            print("Distance is too small, continuing..")
            return None
        print("Logical qudit=", i, "Distance=", w)
        distance_list_x.append(w)

    distance_x = np.amin(distance_list_x)

    print("Found distance x", distance_x)
    print("[[", n, ",", K, ",", distance_x, "]]_" + str(qudit))
    code_dict["final_depiction"] = f"[[{n},{K},{distance_x}]]_{qudit}, kd^2/n = {K*distance_x**2/n:.3f}, k/2n = {K/(2*n):.3f}"
    return (A_mod, B_mod), code_dict, distance_x


def evaluate_candidates_in_parallel(candidates, max_workers=None):
    if not candidates:
        return []

    max_workers = max_workers or min(max(1, os.cpu_count() or 1), len(candidates))
    if len(candidates) == 1:
        return [evaluate_code_candidate(candidates[0])]

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        print("Doing things!")
        return list(executor.map(evaluate_code_candidate, candidates))





def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the qudit experiment."
    )

    parser.add_argument("--qudit", type=int, default=3)

    parser.add_argument("--ell", type=int, default=4)
    parser.add_argument("--m", type=int, default=3)

    parser.add_argument("--base-d", type=int, default=4, dest="base_d")

    parser.add_argument(
        "--A",
        type=str,
        default="1,0;2,0",
        help='Semicolon-separated tuples, e.g. "1,0;2,0"',
    )

    parser.add_argument(
        "--B",
        type=str,
        default="3,0;0,1;0,2",
        help='Semicolon-separated tuples, e.g. "3,0;0,1;0,2"',
    )

    parser.add_argument(
        "--factorA",
        type=int,
        nargs="+",
        default=[1, 1],
    )

    parser.add_argument(
        "--factorB",
        type=int,
        nargs="+",
        default=[2, 2, 2],
    )

    parser.add_argument("--u", type=int, default=2)
    parser.add_argument("--t", type=int, default=2)

    args = parser.parse_args()

    def parse_poly(s):
        return tuple(
            tuple(map(int, item.split(",")))
            for item in s.split(";")
        )

    args.A = parse_poly(args.A)
    args.B = parse_poly(args.B)

    return args


args = parse_args()

qudit = args.qudit
ell = args.ell
m = args.m
base_d = args.base_d

A = args.A
B = args.B

factorA = args.factorA
factorB = args.factorB

u = args.u
t = args.t

ai1 = bi1 = list(range(u - 1))
ai2 = bi2 = list(range(t - 1))

ell_mod = ell * u
m_mod = m * t

# check base code for connectivity:
base_code_dict={"ell":ell,"m":m,"A":A,"B":B,"qudit":qudit,"factorA":factorA,"factorB":factorB,"gamma1":gamma1,"gamma2":gamma2,"delta1":delta1,"delta2":delta2, "final_depiction":None}
Hx,Hz=get_bicycle_code(base_code_dict)
n,K,HZ,HX,lz,lx=qudit_css_code(qudit,to_array(Hx),to_array(Hz))
Tconn = graph_connectivity(Hx, Hz, HX, HZ)
print_as_polynomial(factorA, A, "A")
print_as_polynomial(factorB, B, "B")
print(f"For base code: [[{n},{K},{base_d}]]_{qudit}, kd^2/n = {K*base_d**2/n:.3f}, k/2n = {K/(2*n):.3f}")
if not Tconn:
    raise 

number_found = 0 
store_code_dict = {}
timeout = time.time() + 60*24  # 24 minutes from now
parallel_workers = max(1, min(os.cpu_count() or 1, 32))
print(f"Number of parallel workers {parallel_workers}")
while number_found < 10:
        if(time.time() > timeout):
            print("Timeout reached, stopping search and printing results to file.")
            break

        candidate_batch = []
        while len(candidate_batch) < parallel_workers:
            A_mod = [(a[0]+ell*random.choice(ai1), a[1]+m*random.choice(ai2)) for a in A]
            B_mod = [(b[0]+ell*random.choice(bi1), b[1]+m*random.choice(bi2)) for b in B]

            A_mod = tuple(prune.reduce_polynomial(A_mod))
            B_mod = tuple(prune.reduce_polynomial(B_mod))

            if((A_mod, B_mod) in store_code_dict or (B_mod, A_mod) in store_code_dict):
                print("Duplicate polynomial found, continuing..")
                continue

            print_as_polynomial(factorA, A_mod, "A")
            print_as_polynomial(factorB, B_mod, "B")
            candidate_batch.append((A_mod, B_mod))

        if not candidate_batch:
            continue
        print("Evaluating candidate polynomials: ")

        results = evaluate_candidates_in_parallel(candidate_batch, max_workers=parallel_workers)
        for result in results:
            print(f"Result: {result}")
            if result is None:
                continue
            (A_mod, B_mod), code_dict, _ = result
            store_code_dict[(A_mod, B_mod)] = code_dict
            number_found += 1
            append_code_to_csv(code_dict)




