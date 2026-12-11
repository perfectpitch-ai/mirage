"""Reproduce serial-vs-DSpark correctness, not a throughput benchmark.
Run from any directory; launch only this runner's children and stop only those
children on timeout. Data paths must point to the real prompt/cache fixture.
"""
import argparse,json,os,re,signal,subprocess,time
from pathlib import Path


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs',required=True,type=Path)
    ap.add_argument('--draft-context',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--pos',type=int,default=27992)
    ap.add_argument('--token',type=int,default=201)
    ap.add_argument('--tokens',type=int,choices=(6,8),default=6,help='Physical graph rows; tensor-core MMA uses at least eight columns')
    ap.add_argument('--blocks',type=int,default=130)
    ap.add_argument('--serial-steps',type=int,default=800)
    ap.add_argument('--strict-blocks',type=int,default=80)
    ap.add_argument('--timeout',type=int,default=1800)
    args=ap.parse_args()
    assert args.inputs.is_dir() and args.draft_context.is_file()
    assert args.blocks>0 and args.serial_steps>=6*args.blocks+4
    args.out.mkdir(parents=True,exist_ok=False)
    demo=Path(__file__).resolve().parent
    base=os.environ.copy()
    # Unset numerical/debug overrides from previous experiments. Keep library/
    # toolchain/fixture settings used by run_e2e40; set essential semantics below.
    for k in list(base):
        if k.startswith(('DSV41_E2E_','DSV41_SPEC_','DSV41_VERIFY_','DSV41_BRANCH_','DSV41_STOCK_','DSV41_TARGET_LAYER_')) or k == 'DSV41_DRAFT_AUDIT':
            base.pop(k)
    base.update(GSLOTS='0',NKV='0',STATIC_TOKENS=str(args.tokens),JOBS='8',POS=str(args.pos),INPUTS=str(args.inputs.resolve()),
                EXTRA='-DSA_SHARED_RING -DKVP_LOC_FROM_POS=0',GRAPH='1',LAYERS='40',REPS='1',WARMUP='0',
                DSV41_E2E_GEN='1',DSV41_E2E_DRAFT='1',DSV41_E2E_SPEC_DSPARK='1',DSV41_E2E_SPEC_DYNAMIC_EG='1',
                DSV41_E2E_STEP_BARRIER='1',DSV41_DRAFT_FULL_CONTEXT='1',
                DSV41_DRAFT_CONTEXT_FILE=str(args.draft_context.resolve()),E2E_ARGS='--token '+str(args.token),
                DSV41_E2E_GEN_FORCE='361,38783,33251,1698,7709,81118,8180')
    stamp=time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid())
    def launch(kind,**overrides):
        env=base.copy();env.update(overrides);env['TAG']='regression_'+stamp+'_'+kind
        logpath=args.out/(kind+'_launcher.log')
        with logpath.open('w') as log:
            p=subprocess.Popen(['bash',str(demo/'run_e2e40.sh')],cwd=demo,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:rc=p.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=15)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                raise RuntimeError(kind+' timeout; only own process group stopped')
        text=logpath.read_text();match=re.search(r'^e2e40[^:]*: (\S+)$',text,re.MULTILINE)
        if rc or not match:raise RuntimeError(kind+' failed rc='+str(rc)+'; '+str(logpath))
        run=Path(match.group(1))
        (args.out/(kind+'_run.txt')).write_text(str(run)+'\n')
        return run
    if args.strict_blocks:
        strict=launch('strict',DSV41_E2E_SPEC=str(args.strict_blocks),DSV41_E2E_SPEC_WARM='4',DSV41_VERIFY_BRANCH_AUDIT='-3')
        audits=[json.loads(x) for x in (strict/'verify_blocks_audit.jsonl').read_text().splitlines()]
        assert len(audits)==args.strict_blocks and all(len(b['all_ranks_ok'])==8 and all(b['all_ranks_ok']) for b in audits)
    serial=launch('serial',DSV41_E2E_SPEC='1',DSV41_E2E_SPEC_WARM=str(args.serial_steps),DSV41_SPEC_SERIAL_ONLY='1')
    reference=json.loads((serial/'serial_output_ids.json').read_text())
    assert len(reference)==args.serial_steps+2
    spec=launch('spec',DSV41_E2E_SPEC=str(args.blocks),DSV41_E2E_SPEC_WARM='4',DSV41_E2E_SPEC_REFERENCE=str(serial/'serial_output_ids.json'))
    output=json.loads((spec/'spec_output_ids.json').read_text());blocks=json.loads((spec/'spec_blocks.json').read_text())
    assert len(blocks)==args.blocks and output==reference[:len(output)]
    accepted=sum(b['correct_drafts'] for b in blocks)
    result=dict(status='PASS',serial=str(serial),spec=str(spec),blocks=len(blocks),checked_ids=len(output),
                accepted=accepted,proposed=5*len(blocks),draft_acceptance=accepted/(5*len(blocks)),
                mean_raw_accept_length=1+accepted/len(blocks),strict_blocks=args.strict_blocks,
                physical_rows=args.tokens,verify_rows=6,proposal_rows=5)
    (args.out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
