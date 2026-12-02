"""[新增 2026-11-29] 省内存地构建 GEARS 的 GO 相似图（top-k），结果缓存成小文件。

原因：GEARS 在 model_initialize 里读取 go_essential_all.csv（约 1,200 万行、355 MB），
再用 groupby('target').apply(nlargest) 取每个基因最相似的 k+1 个基因。这一步在 12 GB 内存的
免费 Colab 上会把进程撑爆（exit code 137）。

这里按 target 分批执行 GEARS 原本的 nlargest 代码，结果与原实现逐行相同
（同样的边、同样的顺序、同样的数值），只是峰值内存小得多。
"""
import os
import pandas as pd


def build_go_topk(src, dst, k, batch=500):
    # 基因名用 category 存，内存约为原来的十分之一；importance 仍是 float64，和原实现一样
    full = pd.read_csv(src, dtype={'source': 'category', 'target': 'category'})
    targets = sorted(full.target.cat.categories)        # 和 groupby('target') 的默认顺序一致
    out = []
    for i in range(0, len(targets), batch):
        # 每批取若干 target 的全部行（保持文件里的原始顺序），再执行 GEARS 原本那一行代码。
        # 每个 target 的结果只取决于它自己的行，所以分批计算与一次性计算逐行相同。
        sub = full[full.target.isin(targets[i:i + batch])].astype({'source': str, 'target': str})
        out.append(sub.groupby('target').apply(lambda x: x.nlargest(k + 1, ['importance'])).reset_index(drop=True))
    df = pd.concat(out, ignore_index=True)[['source', 'target', 'importance']]
    df.to_csv(dst, index=False)
    return df


def patch_gears_go_graph(data_dir):
    """让 GEARS 读取缓存好的 top-k GO 图，而不是在内存里重新计算。缓存不存在时先构建一次。"""
    import gears.gears as gg
    orig = gg.get_similarity_network

    def patched(network_type, **kw):
        if network_type == 'go' and kw.get('default_pert_graph', True):
            k = kw['k']
            cache = os.path.join(data_dir, f'go_essential_all_top{k + 1}.csv')
            if not os.path.exists(cache):
                print(f'building GO top-{k + 1} cache (one-time) ->', cache, flush=True)
                build_go_topk(os.path.join(data_dir, 'go_essential_all', 'go_essential_all.csv'), cache, k)
            return pd.read_csv(cache)
        return orig(network_type=network_type, **kw)

    gg.get_similarity_network = patched


if __name__ == '__main__':      # 单独运行：python code/go_cache.py data   （在包根目录）
    import sys
    d = sys.argv[1] if len(sys.argv) > 1 else 'data'
    build_go_topk(os.path.join(d, 'go_essential_all', 'go_essential_all.csv'), os.path.join(d, 'go_essential_all_top21.csv'), 20)
    print('saved', os.path.join(d, 'go_essential_all_top21.csv'))
