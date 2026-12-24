# tabular-ml-harness

> A Claude Code skill that hands a yes/no prediction problem on a CSV to a fresh AI agent and gets back a model, an experiment log and a report. Programs, not prompts, stop it from peeking at the holdout, using leaked columns, skipping its log or quitting early. The holdout is scored once, next to a plain logistic regression. Documentation is in Traditional Chinese.

把一份表格資料的「是／否」預測題，交給一個全新的 AI agent 從頭做完：看資料、做實驗、選模型、寫報告。重點不是讓模型更準，而是**過程查得到、重跑得出來、偷看答案會被程式擋下來**。

## 適合和不適合

| 適合 | 不適合 |
|---|---|
| 答案剛好兩種：會不會流失、違約、下單、故障 | 預測數字（房價、銷量）、三種以上的類別。之後的版本再說 |
| 一份 CSV，約一千列以上 | 影像、長文字 |
| 之後要向別人說明怎麼做的 | 只想知道大概能預測到什麼程度，直接問 AI 比較快也比較便宜 |

**任務書寫得詳細，不會讓模型比較準。** 我用另一份資料比過三種寫法，各跑三次：一句話、一般長度、完整任務書加檢查程式。ROC-AUC（排序準不準，0.5 是亂猜，1 是全對）九次都落在 0.825～0.828；完整版的 PR-AUC 還低了約 0.01，平均成本 2.22 美元，一句話版 0.34 美元。多花的成本換到的是紀錄和檢查。那次用的是這套程式的前身，只測過一份資料。

## 安裝

需要：Python 3.11 以上、已登入的 [Claude Code CLI](https://code.claude.com/docs)。只在 Windows 11 實測過；macOS 和 Linux 的路徑有寫，但沒有測。

```powershell
git clone https://github.com/shao1002/tabular-ml-harness "$HOME/.claude/skills/tabular-ml-harness"
```

```powershell
cd "$HOME/.claude/skills/tabular-ml-harness"
```

```powershell
python tmh.py setup
```

`setup` 會在 `~/.tabular-ml-harness/` 建一個專用的虛擬環境，不會動到你原本的 Python。

## 最短的用法

**在 Claude Code 裡**：開一個新對話，說「用 tabular-ml-harness 處理 D:/work/customers.csv，我想預測誰會流失」。它會問你幾個關鍵問題、檢查資料，取得你同意後才開始跑。

**自己下指令**，用附的公開資料（台灣信用卡客戶，30,000 列）：

```powershell
python examples/credit-default/get_data.py
```

```powershell
python tmh.py check examples/credit-default/task.toml
```

```powershell
python tmh.py new examples/credit-default/task.toml --run credit1
```

```powershell
python tmh.py run credit1 --model claude-sonnet-5-6
```

```powershell
python tmh.py audit credit1
```

```powershell
python tmh.py verify credit1
```

```powershell
python tmh.py score credit1
```

只有 `run` 會用到 Claude 額度，其他都在你的電腦上算。換成自己的資料：複製 `templates/task.toml`，照裡面的註解填。

## 它怎麼運作

```
你的 CSV ─ check ─ new ─┬─ 工作區（agent 只看得到這裡）─ run ─ audit ─ verify ─┐
                        └─ 保留資料（特徵和答案都鎖起來）────────────── score（一次）
```

1. **切分**：先把一部分資料鎖起來。設定檔要選切法：有時間就照時間，同一個對象有很多列就照對象，都沒有才隨機。有時間欄卻想隨機切，要寫理由才會放行。預測「未來 30 天」這種題目，訓練時會排除答案還沒揭曉的列。
2. **實驗**：agent 每個實驗寫一個檔案，由固定的程式計分和記錄。前兩個一定是「亂猜」和「簡單的羅吉斯迴歸」，之後每個模型都要跟它們比。
3. **選模型**：由程式照固定規則選，agent 不能自己挑。分數差不多就選簡單的；一樣簡單就選分數高的。
4. **收工**：報告、模型、紀錄都通過驗收才能結束。
5. **評分**：保留資料只打開一次，同時評最後的模型和簡單的羅吉斯迴歸，直接看出多花的力氣有沒有用。

## 實際跑過的結果

2026-12-24 用附的信用卡資料跑一次（claude-sonnet-5-6，10.5 分鐘，依 API 定價約 0.90 美元）。24,000 列給 agent，6,000 列鎖起來最後評分：

| 保留資料上的分數 | 最後的模型（梯度提升） | 簡單的羅吉斯迴歸 | 差距的 95% 區間 |
|---|---|---|---|
| ROC-AUC | 0.7805 | 0.7100 | 0.058～0.085 |
| PR-AUC | 0.5610 | 0.4948 | 0.050～0.082 |
| 正類 F1 | 0.5411 | 0.5002 | 沒有算 |

- 照預設門檻標出 1,334 人，其中 720 人真的違約（54%）；全部 1,327 位違約者抓到 54%。
- agent 事前估計 ROC-AUC 是 0.785，和實際的 0.7805 接近。
- 8 個實驗在乾淨副本重跑，分數全部相同。
- 檢查程式擋了 2 個動作：一個想把暫存檔寫到工作區外（該擋），一個是誤擋（已修正）。另有 3 個指令被 Claude Code 自己的權限規則拒絕，agent 換寫法後繼續。

**這次執行用的是現在版本的前一版。** 跑完後依審查修了切分、門檻和檢查程式的問題。新版沒有再花額度從頭跑一次，只做了兩件事：把同樣 8 個實驗放進新版重跑，驗證分數和選出的模型都相同；再用很短的對話確認 Claude Code 裡的檢查會生效。新版的門檻算得比較細（0.2968，原本是 0.30），所以上面的 F1 和標出的人數只屬於前一版。

只跑過一次、一份資料，不能當成其他題目的保證。這份資料是 2005 年的，模型不能直接用在現在的客戶。

## 資料夾內容

| 位置 | 內容 |
|---|---|
| `SKILL.md` | Claude Code 讀的說明：什麼時候用、怎麼做、怎麼回報 |
| `tmh.py` | 唯一的指令入口 |
| `templates/` | 題目設定檔（每一項都有註解）和任務書樣板 |
| `scripts/` | 在工作區外執行：檢查設定、切分、啟動、稽核、複驗、評分 |
| `workspace/` | 放進工作區的檢查程式：動作檢查、Python 沙盒、實驗紀錄、收工驗收 |
| `examples/credit-default/` | 公開資料範例 |
| `references/limits.md` | 擋得住什麼、擋不住什麼 |
| `tests/` | 測試，每一種違規都有對應的案例；不需要 Claude 額度 |

跑測試（約 2～3 分鐘，要先執行過 `setup`）：

```powershell
& "$HOME/.tabular-ml-harness/venv/Scripts/python.exe" -m pytest -q tests
```

執行產生的東西都在 `~/.tabular-ml-harness/`：`runs/` 是工作區，`vault/` 是保留資料和分數，`logs/` 是完整的執行紀錄。

## 限制

- **不是完全隔離。** 它擋的是 AI 不小心或貪快的犯規，擋不住存心破解，也看不到原生函式庫自己開的檔案。完整清單在 [references/limits.md](references/limits.md)。
- **弱一點的洩漏要靠人看。** 單獨一欄就幾乎等於答案時會自動停下；沒那麼明顯的，只會列出來請你判斷。
- **同一份保留資料看越多次，分數越不可信。** 程式會認出同一份原始檔的同一批列並提醒你看過幾次，但不會阻止你建新的工作區。
- **只支援 Claude Code。** 動作檢查和收工驗收靠它的 hook 執行，換成其他 agent 就不會生效。
- **`logs/` 不要公開。** 完整紀錄可能包含你的帳號資訊和電腦路徑。
- 模型找到的是關聯，不是因果。用在會影響人的決定之前，要另外檢查對不同族群是否公平。

## 授權和資料來源

程式和文件用 [MIT 授權](LICENSE)：可以自由使用、修改和散布，請保留版權聲明；程式照現狀提供，不附保證。

範例資料另有自己的授權：Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H ，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。資料不在這個 repo 裡，由 `get_data.py` 從 UCI 下載，並把欄名換成看得懂的英文。
