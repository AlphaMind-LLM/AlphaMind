import inspect
from operators import rank, ts_corr, ts_std_dev, multiply, add, divide

def factor_0128(data, **kwargs):
    # 1. 计算 rank(open)
    data_rank_open = rank(data['open'])
    # 2. 计算 rank(amount)
    data_rank_amount = rank(data['amount'])
    # 3. 计算 ts_corr(rank(open), rank(amount), 5)
    data_ts_corr = ts_corr(data_rank_open, data_rank_amount, 5)
    # 4. 计算 rank(ts_corr(rank(open), rank(amount), 5))
    data_rank_ts_corr = rank(data_ts_corr)
    # 5. 计算 -1 * rank(ts_corr(rank(open), rank(amount), 5))
    neg_rank_corr = multiply(-1, data_rank_ts_corr)

    # 6. 计算 ts_std_dev(close, 10)
    std_dev_close = ts_std_dev(data['close'], 10)
    # 7. 计算 ts_std_dev(vol, 10)
    std_dev_vol = ts_std_dev(data['vol'], 10)
    # 8. 计算 add(ts_std_dev(close, 10), ts_std_dev(vol, 10))
    sum_std_dev = add(std_dev_close, std_dev_vol)
    # 9. 计算 1 / add(ts_std_dev(close, 10), ts_std_dev(vol, 10))
    inv_sum_std_dev = divide(1, sum_std_dev)

    # 10. 计算 (-1 * rank(ts_corr(rank(open), rank(amount), 5))) * (1 / add(ts_std_dev(close, 10), ts_std_dev(vol, 10)))
    factor = multiply(neg_rank_corr, inv_sum_std_dev)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()