"""Check actual speculative trace token, acceptance and absolute-position alignment."""
import argparse
import json
from pathlib import Path


def check(run):
    blocks = json.loads((run / 'spec_blocks.json').read_text())
    output = json.loads((run / 'spec_output_ids.json').read_text())
    errors = []
    # Output ID0 belongs at prompt_len (the pending token after prefill).
    # Explicit metadata, not a guessed prompt length, supplies that origin.
    return blocks, output, errors


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run', type=Path)
    ap.add_argument('--prompt-tokens', required=True, type=int)
    ap.add_argument('--reference', type=Path)
    args = ap.parse_args()
    blocks, output, errors = check(args.run)
    for i, b in enumerate(blocks):
        p, k = b['anchor_pos'], b['correct_drafts']
        j = p - args.prompt_tokens
        if len(b['draft_tokens']) != 5 or len(b['target_predict']) != 6:
            errors.append([i, 'proposal/verify width'])
        if not 0 <= k <= 5 or not 0 <= j < len(output):
            errors.append([i, 'accepted count or position bounds'])
            continue
        if output[j] != b['anchor_token']:
            errors.append([i, 'anchor token at absolute position'])
        if output[j + 1:j + 1 + k] != b['draft_tokens'][:k]:
            errors.append([i, 'accepted output slice'])
        if j + 1 + k >= len(output) or output[j + 1 + k] != b['bonus_token']:
            errors.append([i, 'bonus output position'])
        if any(b['target_predict'][r] != b['draft_tokens'][r] for r in range(k)):
            errors.append([i, 'accepted draft not predicted'])
        if k < 5 and b['target_predict'][k] == b['draft_tokens'][k]:
            errors.append([i, 'stopped before first rejection'])
        if b['bonus_token'] != b['target_predict'][k]:
            errors.append([i, 'bonus differs from target row k'])
        if i + 1 < len(blocks):
            if blocks[i + 1]['anchor_pos'] != p + k + 1:
                errors.append([i, 'next anchor position'])
            if blocks[i + 1]['anchor_token'] != b['bonus_token']:
                errors.append([i, 'next anchor token'])
    if args.reference:
        reference = json.loads(args.reference.read_text())
        if len(reference) < len(output) or output != reference[:len(output)]:
            errors.append(['reference', 'independent output prefix mismatch'])
    report = dict(status='PASS' if not errors else 'FAILED', blocks=len(blocks),
                  output_ids=len(output), proposal_width=5, verify_width=6,
                  accepted=sum(b['correct_drafts'] for b in blocks), errors=errors)
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
