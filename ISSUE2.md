# Issue #2: 計画を検査して実行するハーネス

Python風の命令列をデータとして読み、固定のシミュレーターAPIに対応づけます。任意のPythonプログラムは実行しません。ASCIIで `pick()`、`move(x, y)`（非負の整数リテラル）、`drop()` のみ。最大4,096バイト、1〜20命令。プレビューと実行は検査済みの同じ不変タプルを使います。実行時はライブ状態で再検査します。

## Pythonだけで動作確認（既知のテスト入力のみ）

```sh
python3 -B -m unittest discover -s tests -v
printf 'pick()\nmove(2, 2)\nmove(3, 2)\nmove(4, 2)\nmove(5, 2)\ndrop()\n' |
  python3 -B harness.py --inject-obstacle
```

結果はJSON。 `preview.status` は `OK`、 `execution.status` は `BLOCKED`、座標は `[2,2]`、 `carrying` は `true`。停止ケースの終了コードは1。フラグを外すと `OK`、箱が `[5,2]`、 `carrying` は `false`、終了コード0。構文拒否は2。直接のPython呼び出しはコンテナ隔離なしで、信頼済みの例とユニットテスト用です。

## Dockerで隔離して実行

```sh
docker build -t amp-gridworld-worker:local .
printf 'pick()\nmove(2, 2)\nmove(3, 2)\nmove(4, 2)\nmove(5, 2)\ndrop()\n' |
  python3 -B run_isolated.py --inject-obstacle
```

実行時はネットワークなし、読み取り専用ルート、非root、capabilityなし、ホストからのマウント・環境変数転送なし。ビルド時はベースイメージ取得の通信が必要な場合があります。起動後5秒でタイムアウトし、ランチャーが自分のコンテナを削除します。タイムアウト時は124、Dockerやイメージが利用できない場合は125で、隔離なしの実行に切り替えません。再計画やLLM接続は対象外です。
