# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Simple CLI: validate and fuse NPZ files without accessing network/services."""
import argparse
import json
import sys
import numpy as np
from . import __version__
from .core import fuse_blocks, certified_strength


def main(argv=None):
    p=argparse.ArgumentParser(prog="bargcc",description="BARG-CC certified multi-view block fusion")
    p.add_argument("--version",action="version",version=__version__)
    sub=p.add_subparsers(dest="cmd",required=True)
    c=sub.add_parser("certify",help="print certified kappa limit")
    c.add_argument("--rho",type=float,required=True)
    c.add_argument("--views",type=int,required=True)
    f=sub.add_parser("fuse",help="fuse an NPZ with keys view_0,...,mask, optionally scores")
    f.add_argument("input",help="input .npz")
    f.add_argument("output",help="output .npz")
    f.add_argument("--kappa",type=float,default=0.0)
    f.add_argument("--rho",type=float)
    f.add_argument("--dimension-balance",action="store_true")
    f.add_argument("--row-normalize",action="store_true")
    a=sub.add_parser("audit",help="certify Euclidean assignments from an NPZ")
    a.add_argument("input",help="input NPZ: embeddings, centroids, error_bounds, optional center_error_bounds")
    a.add_argument("output",help="new output NPZ: certified, labels")
    a.add_argument("--exact",action="store_true",help="bypass the fixed-center floating filter")
    args=p.parse_args(argv)
    if args.cmd=="audit":
        from .audit_cli import run_audit
        try:
            run_audit(args.input,args.output,exact=args.exact)
        except (ValueError,OSError,TypeError,AttributeError,KeyError) as exc:
            p.error(str(exc))
        return
    if args.cmd=="certify":
        print(json.dumps({"rho":args.rho,"max_available":args.views,"kappa_limit":certified_strength(args.rho,args.views)},indent=2))
    elif args.cmd=="fuse":
        with np.load(args.input, allow_pickle=False) as obj:
            mask=obj["mask"]
            keys=[f"view_{i}" for i in range(mask.shape[1])]
            views=[obj[k] for k in keys]
            scores=obj["scores"] if "scores" in obj else None
        fused, alpha, cert=fuse_blocks(views,mask,scores,kappa=args.kappa,rho=args.rho,
                        dimension_balance=args.dimension_balance,row_normalize=args.row_normalize)
        np.savez_compressed(args.output,fused=fused,weights=alpha,mask=mask)
        print(json.dumps({"output":args.output,"shape":list(fused.shape),"certified":cert.certified},indent=2))

if __name__=="__main__":
    main()
