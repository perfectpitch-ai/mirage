"""DSV41_SPEC_HEAD_IN_POSTVERIFY=1: the draft head graph's work becomes the end of the post-verify graph.

On the default path (DSV41_SPEC_EAGER_GRAPHS, 13.ar.564) a block replays, one after the other on the stream:
the verify graph; the post-verify graph of the accepted count; the draft reset fill with its rank rendezvous;
the draft head graph (DraftHead in draft_stage_graph.py: the draft rows' positions, the three stages' tables,
the draft input kernel, the pre-verify inputs); the draft tail graph (the six stage launches and the
pre-verify work).

With this switch the head's statements are the last nodes of each post-verify graph (one graph per accepted
count), ahead of the reset fill and the tail graph. They are DraftHead.launch's own statements in the same
order: the copies of the pinned host row [P, anchor, hash-prefix length, history length] and of the pinned
hash prefix to the device, then the integer and copy arithmetic and the draft input kernel reading them.
What changes is only who computes the block's four numbers and when the host writes them: the loop's
_eager3_post_verify, right after the verify graph, from the verify result it has in hand:
  * P        = _P + k          (rows _P.._P+k are accepted; the next block's last processed position)
  * anchor   = _out[k]         (the bonus token, the next block's anchor; the accepted drafts are _out[:k])
  * prefix   = _hash_prefix_list over the emitted list as it will be after this block
  * history  = the number of processed positions up to P, at most the ring width
_draft_forward_graphed then finds the head done for this block and replays the tail graph alone. With
DSV41_SPEC_HEAD_IN_POSTVERIFY_CHECK=1 it still computes the four numbers the default way a block later and
asserts they are the ones the graph used.

The head is NOT put into the tail graph in front of the stage launches: that made the draft logits NaN
(13.ar.564; see the report of this change for what the diagnostic found). Here the stage kernels' predecessor
on the stream is what it is on the default path: the reset fill and its rendezvous.
"""
import torch


def wrap_post_verify(post, head):
    """Make every post-verify graph (captured from now on) end with the draft head's work."""
    orig = post._launch

    def launch(n):
        orig(n)
        head.launch()

    post._launch = launch
    return orig
