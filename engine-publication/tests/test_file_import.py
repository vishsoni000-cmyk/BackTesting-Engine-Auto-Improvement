from io import BytesIO

import pandas as pd
import pytest

from autobacktest.file_import import read_table, replay_signals, replay_fills


def candles():
    days=pd.date_range("2025-01-01","2025-07-01",inclusive="left",freq="D")
    return pd.DataFrame(dict(timestamp=days,open=100.,high=102.,low=98.,close=101.,
                             volume=100.,signal=[int(i%6<3) for i in range(len(days))]))


@pytest.mark.parametrize("extension",["csv","xlsx"])
def test_import_and_reimport_actual_fills(extension):
    frame=candles().sample(frac=1,random_state=4)
    buf=BytesIO()
    if extension=="csv":
        frame.to_csv(buf,index=False)
    else:
        frame.to_excel(buf,index=False)
    imported=read_table("test."+extension,buf.getvalue())
    result=replay_signals(imported,"example",10000,10,5)
    again=replay_fills(result.trades,imported,"actual",10000)
    assert again.final_equity==pytest.approx(result.final_equity)
    assert again.journal["metrics"]["Trade outcomes"]==result.journal["metrics"]["Trade outcomes"]
    assert again.journal["daily"]==result.journal["daily"]


def test_incomplete_or_incompatible_import():
    data=candles()
    with pytest.raises(ValueError,match="six calendar"):
        replay_signals(data.iloc[:-1],"short",10000,0,0)
    data.loc[4,"signal"]=-1
    with pytest.raises(ValueError,match="0/1"):
        replay_signals(data,"short",10000,0,0)
