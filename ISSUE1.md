# Issue #1: 2Dシミュレーターと障害物注入

Python 3.10 以降、標準ライブラリのみ。APIキーや実機は不要です。

```sh
python3 -B -m unittest discover -s tests -v
python3 -B demo_issue1.py
```

デモは `preview: OK` の後で障害物を `(3,2)` に注入し、`execute: BLOCKED` と、グリッパーと箱が `(2,2)` にあり `carrying: true` であることを JSON Lines に出力します。このIssueでは再計画やLLM接続は行いません。
