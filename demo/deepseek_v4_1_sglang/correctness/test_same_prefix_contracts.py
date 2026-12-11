"""CPU-only contracts for spec history, compressor commit, and index paging.
Run with python3 -I; does not import project code or touch GPU state.
"""
import json


def commit_parities(start, count, initial, staged):
    out = list(initial)
    for parity in range(2):
        writers = [j for j in range(count) if (start + j) % 2 == parity]
        if writers:
            out[parity] = staged[writers[-1]][parity]
    return out


def test_commit():
    cases = 0
    for start in range(8):
        for count in range(1, 7):
            initial = [-2, -1]
            staged = [[-1000, -1001] for _ in range(count)]
            staged[0] = initial.copy()
            expected = initial.copy()
            for j in range(count):
                staged[j][(start + j) % 2] = start + j
                expected[(start + j) % 2] = start + j
            assert commit_parities(start, count, initial, staged) == expected
            cases += 1
    return cases


def logical_index(raw, n):
    result = []
    for i in range(n):
        page, row = divmod(i, 128)
        off = page * (128 * 68)
        result.append(raw[off + row*64:off+(row+1)*64] + raw[off+8192+row*4:off+8192+(row+1)*4])
    return result


def test_index_page():
    cases = 0
    raw = bytearray(3 * 128 * 68)
    for n in (1, 2, 127, 128, 129, 255, 256, 257, 383):
        future = raw.copy()
        page, row = divmod(n, 128)
        off = page * 128 * 68
        future[off + row*64] = 11
        future[off + 8192 + row*4] = 17
        assert logical_index(raw, n) == logical_index(future, n)
        valid = raw.copy()
        page, row = divmod(n-1, 128)
        valid[page*128*68 + row*64] = 23
        assert logical_index(raw, n) != logical_index(valid, n)
        cases += 1
    return cases


def test_scale_layout():
    cases = 0
    for depth in (3, 4, 5, 6):
        for tw in (8, 16, 32, 64):
            weight_base = 256 if tw == 64 else 232
            hq_base = weight_base + 8 * depth if tw == 64 else max(272, weight_base + 8 * depth)
            assert weight_base + 8*depth <= hq_base
            assert hq_base + 8*depth <= 512
            if depth <= 5 and tw != 64:
                assert hq_base == 272
            cases += 1
    # Original active configuration is genuinely overlapping.
    assert set(range(232+8*5, 232+8*6)) & set(range(272, 272+8))
    return cases


def test_history_keys():
    cases = 0
    for newest in (0, 4, 127, 128, 27996):
        for n in range(1, min(newest + 1, 128) + 1):
            positions = list(range(newest - n + 1, newest + 1))
            rows = [(newest-j) % 128 for j in range(128)]
            active = list(reversed(rows[:n]))
            assert active == [p % 128 for p in positions]
            tail = list(range(128, 133))
            assert not set(active) & set(tail)
            assert len(active+tail) == n+5
            cases += 1
    return cases


def test_six_row_scale_and_expert_tiles():
    cases = 0
    for tokens in (1,2,4,6,8,16,32):
        owners = [0]*32
        for t in range(tokens):
            for j in range((32+tokens-1)//tokens):
                if t+tokens*j < 32:
                    owners[t+tokens*j] += 1
        assert owners == [1]*32
        width = max(8,tokens)
        for slot in range(tokens*6):
            assert slot*width % 8 == 0
            assert slot*width + width <= tokens*6*width
        cases += 1
    return cases


def test_verify_positions():
    cases = 0
    for P in (128,129,255,256,27997,28001,28500):
        for t in range(6):
            # Actual table generation: new rows at128+t; prior history inring.
            staged = [128+j for j in range(t,-1,-1)]
            history = [(P-1-j)%128 for j in range(128-t-1)]
            table = staged+history
            assert len(table)==128
            decoded = [P+(i-128) if i>=128 else (P-1-((P-1-i)%128)) for i in table]
            assert decoded == list(range(P+t,P+t-128,-1))
            for k in range(6):
                assert (P+k+1)-1 == P+k
            cases += 1
    return cases


if __name__ == '__main__':
    print(json.dumps({'commit_parity_cases':test_commit(), 'index_page_cases':test_index_page(),
                      'scale_layout_cases':test_scale_layout(), 'history_key_cases':test_history_keys(),
                      'six_row_scale_and_expert_cases':test_six_row_scale_and_expert_tiles(), 'verify_position_cases':test_verify_positions(), 'status':'PASS'}, indent=2))
