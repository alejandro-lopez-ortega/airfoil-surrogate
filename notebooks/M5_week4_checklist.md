# M5 — Week 4 of 4: a public URL
**Window:** Mon 16 Nov → Sun 22 Nov 2026 · **Milestone due:** Sun 22 Nov, tag `m5`
**Goal:** the image you built in week 3 runs on Google Cloud Run, anyone with the link gets a polar, and the worst month it can cost is known and capped.
**Gate:** `uv run scripts/check_api.py --url <the public URL>` prints `worst` ≤ 1e-05; the page draws n0012's polar on your phone; tag `m5` is on GitHub.
**Time:** ~5 h. Five weeknights at 1 h; the weekend is slack.
**Format:** ACTION → EXPECTED RESULT. Do not proceed past a failed gate.

*Written Sun 15 Nov from the project files as uploaded on 10 Nov (NOTES.md ends with that evening's latency entry). If you did anything on the repo between Wed 11 and today, tell me before Monday's step.*

---

## Where you are

- **Week 3 closed Tue 10 Nov**, three days early. One image (2.0 GB unpacked, 648 MB compressed) serves the page at `/` and the API at `/polar`, `/health`, `/docs`. `check_api.py` against the container: worst 0.000e+00. 132 data-free tests, 10 data gates.
- **Numbers this week builds on.** Container cold start 3.2 s with files cached, 5.0 s without. Memory after a polar: 531 MiB. One polar: 10.3 ms at 16 threads, 13.9 ms at 2, 20.3 ms at 1; XFOIL 1.20 s.
- **Host decided 10 Nov: Cloud Run**, 2 vCPU, 1 GiB, scale to zero, one instance at most.
- **M5's definition of done** (August roadmap): FastAPI endpoint, Dockerized ✔; Gradio UI ✔; latency benchmark vs XFOIL ✔; *deployed to a free or ~$5/month host* ← this week.
- **Guesses, M5 so far:** yours 5 of 8, mine 3 of 8.

## Three things that changed since the 10 Nov notes

1. **Google now has budgets that stop spending.** Last week's note said a budget only sends emails. A *spend cap* budget pauses one service in one project for the rest of the month when its cost reaches the amount you set, and Cloud Run is one of the four services it covers. Google says enforcement is not instant and the overage is yours, so it turns a bad month into a bad few hours rather than making the bill exact. It works together with `--max-instances 1`, not instead of it (see *What it can cost*).
2. **The image needs no change to run on Cloud Run.** `--port 8000` on the deploy command tells Cloud Run where the container listens, so the Dockerfile's `CMD` stays. I also rehearsed the page behind an HTTPS proxy: Gradio builds its own links as `https://` from the proxy's headers with uvicorn's default settings, so no proxy setting is needed.
3. **The page holds no connection open while idle.** Cloud Run bills an instance for as long as any request is open. A stand-in page with your layout (file, examples, slider, button, plots) opens no long-lived stream, so an open tab costs nothing between clicks. Monday checks this on the real page.

## Six decisions built into this plan

Veto before Monday's step.

**1. Deploy the image you already verified; changes go in a second revision.** Wednesday's deploy is `airfoil-surrogate:m5w3`, byte for byte the image that printed worst 0 on 10 Nov. If something differs on Cloud Run, the host is the only thing that changed. Thursday's code (the rate limit) ships as revision 2.

**2. You build, Google runs.** The image is pushed from your machine to Artifact Registry. Not a build on Google's side: `models/` is gitignored, so a source upload wouldn't carry the networks, and the image is already proven. `dvc pull` inside a cloud build stays parked.

**3. us-west1, 2 vCPU, 1 GiB, `--max-instances 1`, `--concurrency 20`, no minimum instance.** Oregon is the closest region at the lower (Tier 1) prices, the ones the free allowance is counted in. Concurrency is how many requests the instance takes at once; the default is 80 or 160 depending on which Google page you read, so it is set by hand. Twenty is plenty for a page load plus a few callers on two CPUs, and the rest wait at Google's edge.

**4. Three stops on spending.** A Free Trial account, which cannot be charged at all; a $5 spend cap on Cloud Run; one instance at most, which bounds how fast the meter can run. Details below.

**5. A rate limit on `/polar`: 60 calls a minute per address, in the app, off unless `AIRFOIL_RATE_LIMIT` is set.** What it does: stops one script from taking the whole instance. What it doesn't: protect the bill, because a refused request is still a request, which wakes the instance and is counted; decision 4 does that. The page isn't limited: Gradio already runs one compute at a time. Sixty lets `check_api.py --n 50` pass and holds one address to about 6 % of the instance. **This is the item to veto or drop if a day goes**: the README then keeps the word "unthrottled".

**6. The deployment is a script in git** (`scripts/deploy_cloudrun.sh`). It refuses a dirty tree and tags the image with the commit, so the live revision always names the code it runs: the same rule as `git_dirty` in MLflow.

## What it can cost

Request-based billing, Tier 1 prices (us-west1), read from Google's pricing page today: $0.000024 per vCPU-second, $0.0000025 per GiB-second, $0.40 per million requests. Free each month: 180,000 vCPU-s, 360,000 GiB-s, 2 M requests. The instance is billed while it starts and while at least one request is open; asleep it costs nothing.

- **Free:** 180,000 vCPU-s at 2 vCPU is **25 busy hours a month**: about 6,000 visits at last week's pessimistic 15 s each.
- **Past that, compute:** 2 × $0.000024 + 1 × $0.0000025 = $0.0000505 a second, **$0.18 per busy hour**. One instance can't run this meter faster.
- **Past that, requests:** $0.40 per million after the 2 M. A visit is ~50 requests, so ordinary traffic never gets there. A deliberate flood of trivial requests is the one thing I can't bound well from here: a small instance might answer around a thousand a second, which is about $1.50 an hour.
- **Stop 1, the Free Trial:** a new Google Cloud account gets $300 of credit for 90 days and is not charged unless you upgrade it by hand. When it ends (about 15 Feb 2027 if you sign up Tuesday) everything stops, with 30 days to upgrade and recover. Note the sign-up date; day 80 is when you decide whether the demo is worth a paid account, with 80 days of real traffic to look at.
- **Stop 2, the spend cap, $5 on Cloud Run:** when reached, the service is paused until the 1st of the next month (or until you edit the budget). Google's page says the cap counts *gross* cost, before credits and discounts, and the pricing page calls the free allowance a discount. If that reading is right, 25 busy hours cost $4.55 gross, so a $5 cap pauses the service about when the free allowance runs out and you pay roughly nothing. If the cap counts net cost instead, you pay up to $5. Either way it matches the roadmap's "free or ~$5/month". That reading is mine; the budget page will show which after a few days of traffic.
- **Stop 3, one instance:** bounds the compute meter at $0.18 an hour while the cap catches up.
- **Worst case:** on the trial, nothing. On a paid account, $5 plus whatever accrues between crossing the cap and Google enforcing it: $0.18 an hour in ordinary abuse, up to ~$1.70 an hour under a deliberate flood. Last week's ~$200 assumed nobody stopped it for a month.
- **Artifact Registry:** 0.5 GB free, then $0.10 per GB a month. The image is 0.65 GB: about 1.5 cents.

## Three guesses, before any number exists

In `NOTES.md` on Monday, yours beside mine.

1. **Cold start on Cloud Run**, the first `/health` after the service has slept. Mine: **12 s**. Your container takes 3.2–5.0 s on a 16-core Zen 5 with NVMe; Cloud Run has to fetch the image's files over a network and import torch on slower cores, with extra CPU while it starts.
2. **`check_api.py` against Cloud Run: zero, or not?** Mine: **not zero, about 1e-6**, inside the 1e-5 bar. The container on your machine gave exactly 0 because it ran on the same CPU. Google's CPU may send torch's matrix multiply down a different vector path, and it will run 2 threads, not 16. Monday's run B says what the thread count alone does.
3. **Server time for one polar on Cloud Run's 2 vCPUs.** Mine: **60 ms**. Your machine does it in ~20 ms at 2 threads with HTTP included; Google describes a vCPU as about one hardware thread of a server core, which I'd put at a third of a Zen 5 core.

## The week at a glance

| Day | Time | What | Gate |
|---|---|---|---|
| Mon 16 | 1 h | Cloud Run's limits rehearsed on your machine; the idle-tab check; gcloud installed; guesses | `check_api.py` worst ≤ 1e-05 at 2 CPUs and 1 GiB |
| Tue 17 | 1 h | Google Cloud account, project, the spend cap, Artifact Registry; push `m5w3` | the image is in the registry |
| Wed 18 | 1 h | deploy; the three guesses scored | **the week's gate:** `check_api.py --url` worst ≤ 1e-05; the page on your phone |
| Thu 19 | 1 h | the rate limit, the upload cap, the deploy script; revision 2 | 138 passed; the 61st call in a minute gets a 429 |
| Fri 20 | 1 h | README, NOTES, `pytest -m data`, merge, deploy from `main`, tag | tag `m5` on GitHub; CI green |
| Sat/Sun | — | slack | — |

---

## Mon 16 Nov — Cloud Run's conditions, on your machine (1 h)

Nothing here needs an account.

- [ ] **Clean tree, image still there.** → nothing printed; one line for `m5w3`. (If the image is gone, rebuild with the README's `docker build` line and tag it `m5w3`.)
  ```bash
  cd ~/airfoil-surrogate && git switch main && git pull && git status --short
  docker images airfoil-surrogate:m5w3
  ```
- [ ] **Three guesses in `NOTES.md`.**
- [ ] **Run A: 2 CPUs, 1 GiB, torch left alone.** → `/health` shows `torch_threads` (expect 16: `--cpus` is a ration of CPU time, and torch still counts the machine's cores). `worst 0.000e+00`. The median: expect several times worse than last week's 14 ms, sixteen threads squeezed into two CPUs' worth of time. Memory: ~530 MiB of 1 GiB.
  ```bash
  docker run --rm -d -p 8000:8000 --cpus 2 --memory 1g --name afs airfoil-surrogate:m5w3
  until curl -sf localhost:8000/health; do sleep 0.2; done; echo
  uv run scripts/check_api.py | tail -3
  docker stats --no-stream afs
  docker stop afs
  ```
- [ ] **Run B: the same, with torch told it has two.** → `torch_threads` 2; the median back near 20 ms; `worst` ≤ 1e-05. Whether it is exactly 0 is a small finding: the script's own copy of the model runs 16 threads, the container 2, so this says whether the thread count alone moves the digits. Both medians into `NOTES.md`: this is why Wednesday reads `torch_threads` off the deployed `/health` first.
  ```bash
  docker run --rm -d -p 8000:8000 --cpus 2 --memory 1g -e OMP_NUM_THREADS=2 --name afs airfoil-surrogate:m5w3
  until curl -sf localhost:8000/health; do sleep 0.2; done; echo
  uv run scripts/check_api.py | tail -3
  ```
- [ ] **The idle-tab check**, with run B still up. Open `http://localhost:8000`, press F12, *Network* tab, reload, click an example, *Compute polar*. Wait ten seconds. → no request still pending (no stream that never finishes). Write "none" or its path in `NOTES.md`. Then `docker stop afs`.
- [ ] **gcloud.** → `Google Cloud SDK 593.x` or later.
  ```bash
  sudo apt-get update && sudo apt-get install ca-certificates gnupg curl
  curl https://packages.cloud.google.com/apt/doc/apt-key.gpg | sudo gpg --dearmor -o /usr/share/keyrings/cloud.google.gpg
  echo "deb [signed-by=/usr/share/keyrings/cloud.google.gpg] https://packages.cloud.google.com/apt cloud-sdk main" | sudo tee -a /etc/apt/sources.list.d/google-cloud-sdk.list
  sudo apt-get update && sudo apt-get install google-cloud-cli
  gcloud --version
  ```

## Tue 17 Nov — the account, the cap, the registry (1 h)

Mostly clicking. Write down what each screen asked for: this is the part nobody can reproduce from the repo.

- [ ] **Sign up** at cloud.google.com/free with the Google account you'll keep for this. → a billing account marked *Free trial*, $300 of credit. It asks for a card to check identity. **Date in `NOTES.md`.** If this Google account has used its trial before, there is no second one: billing is a paid account from day one, and the cap below is your stop.
- [ ] **A project** named `airfoil-surrogate` (console, top bar → *New project*). → note its **project ID** (the name plus a suffix).
- [ ] **gcloud signed in.** → `gcloud config list` shows your account, the project and `region = us-west1`. If no browser opens from WSL, `gcloud init --console-only` prints a link to paste.
  ```bash
  gcloud init
  gcloud config set run/region us-west1
  gcloud services enable run.googleapis.com artifactregistry.googleapis.com
  ```
- [ ] **The spend cap.** Console → *Billing* → *Budgets & alerts* → *Create budget*. Scope: this project, service **Cloud Run**. Amount: **$5**. Actions: **Spend cap enforcement** (the labels may differ a little). → the budget is listed; emails at 50, 80 and 100 % come with it. If the option isn't offered on a trial account, write that down and move on: the trial is the cap until you upgrade.
- [ ] **The registry, and the push.** → the push ends with a `digest: sha256:…` line. Time it.
  ```bash
  gcloud artifacts repositories create airfoil --repository-format=docker --location=us-west1 \
      --description="airfoil-surrogate serving images"
  gcloud auth configure-docker us-west1-docker.pkg.dev
  PROJECT=$(gcloud config get-value project)
  docker tag airfoil-surrogate:m5w3 us-west1-docker.pkg.dev/$PROJECT/airfoil/airfoil-surrogate:m5w3
  time docker push us-west1-docker.pkg.dev/$PROJECT/airfoil/airfoil-surrogate:m5w3
  ```

## Wed 18 Nov — deploy, and the week's gate (1 h)

- [ ] **Deploy revision 1.** → ends with `Service URL: https://airfoil-surrogate-….run.app`. From here the service is public.
  ```bash
  PROJECT=$(gcloud config get-value project)
  gcloud run deploy airfoil-surrogate \
      --image us-west1-docker.pkg.dev/$PROJECT/airfoil/airfoil-surrogate:m5w3 \
      --region us-west1 --port 8000 --cpu 2 --memory 1Gi \
      --max-instances 1 --concurrency 20 --allow-unauthenticated
  URL=$(gcloud run services describe airfoil-surrogate --region us-west1 --format 'value(status.url)')
  curl -s $URL/health; echo
  ```
  → `n_members` 5, `commit` a90ac43, `device` cpu, and **`torch_threads`**: write it down. If it isn't 2, Thursday's script gains `OMP_NUM_THREADS=2`.
  If the page answers 403, the public-access step didn't take: `gcloud run services add-iam-policy-binding airfoil-surrogate --region us-west1 --member=allUsers --role=roles/run.invoker`.
- [ ] **THE GATE.** → `worst` ≤ 1e-05. Zero or not, beside guess 2. The median here is the round trip from your desk with a fresh TLS connection per call, not the model.
  ```bash
  mkdir -p ~/m5w4 && uv run scripts/check_api.py --url $URL | tee ~/m5w4/check_api_cloudrun.txt
  ```
  Above 1e-5: stop, and bring the eight numbers. If Python gives a certificate error instead of numbers, put `SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt` in front of the command.
- [ ] **The page, on your phone**, over mobile data. → the three examples load, a polar draws, the CSV downloads, the address bar shows `https`.
- [ ] **Server time for one polar: guess 3.** The files go in `~/m5w4`, because `/tmp` doesn't survive the night on your machine. → ten lines. Server time ≈ (first byte − tls) − (connect − dns); take the median of the ten.
  ```bash
  mkdir -p ~/m5w4 && uv run python -c "
  import json, os; from airfoil_surrogate.geometry import load_coordinates
  json.dump({'coordinates': load_coordinates('data/raw/uiuc/n0012.dat').tolist(), 're': 1e6, 'name': 'n0012'}, open(os.path.expanduser('~/m5w4/n0012.json'), 'w'))"
  for i in $(seq 10); do curl -s -o /dev/null -X POST $URL/polar -H 'content-type: application/json' -d @$HOME/m5w4/n0012.json \
      -w 'dns %{time_namelookup}  connect %{time_connect}  tls %{time_appconnect}  first byte %{time_starttransfer}  total %{time_total}\n'; done
  ```
- [ ] **The sleep test: guess 1, and what a visitor who walked away sees.** Open the page, load an example, compute once. Then leave the service alone for 20 minutes or more (overnight is fine). Afterwards, in this order:
  ```bash
  curl -s -o /dev/null -w '%{time_total} s\n' $URL/health; curl -s -o /dev/null -w '%{time_total} s\n' $URL/health
  ```
  → the first line is the cold start, the second the warm call. (If the first is a fraction of a second, it hadn't slept yet: wait longer.) Then press *Compute polar* in the tab you left open. → write down what happens. The instance that held your upload is gone, so I expect an error or a request to upload again, not a polar. No fix this week; it goes in the README's limitations as observed. Repeat the two curls on Thursday and Friday before you touch anything: three cold starts for the README.
- [ ] **Memory**, console → Cloud Run → the service → *Metrics*. → container memory around half of 1 GiB.

## Thu 19 Nov — revision 2: the limit, the cap on uploads, the script (1 h)

- [ ] **Branch, and the URL back in the shell.**
  ```bash
  git switch -c m5-deploy
  URL=$(gcloud run services describe airfoil-surrogate --region us-west1 --format 'value(status.url)')
  ```
- [ ] **`api.py`: the five edits of Appendix A.** `ui.py`: two edits.
  1. The mount line gains an upload cap. Cloud Run keeps uploaded files in the instance's memory, and a `.dat` is a few kB:
     ```python
     return gr.mount_gradio_app(app, page, path="/", allowed_paths=[str(EXAMPLES_DIR)], max_file_size="1mb")
     ```
  2. One sentence at the end of `INTRO`, with Wednesday's number: *"This demo sleeps when nobody is using it: the first load after a quiet spell takes about ⟨N⟩ seconds."*
- [ ] **Tests: Appendix B**, appended to `tests/test_api.py`.
- [ ] **GATE 4a.** → `138 passed, 10 deselected` (132 + 6); `All checks passed!`
  ```bash
  uv run ruff check --fix && uv run pytest -m "not data" && uv run ruff check
  ```
- [ ] **GATE 4b: the tests inside the build.** → `137 passed, 1 skipped`. `docker build --target test . 2>&1 | tail -5`
- [ ] **`scripts/deploy_cloudrun.sh`: Appendix C.** `chmod +x`. If Wednesday's `torch_threads` wasn't 2, make the env line `AIRFOIL_RATE_LIMIT=60,OMP_NUM_THREADS=2`. Commit everything, then run it. → it builds, pushes (only the small layers travel), deploys, prints the URL.
  ```bash
  git add -A && git commit -m "m5: rate limit on /polar, upload cap, deploy script" && git push -u origin m5-deploy
  scripts/deploy_cloudrun.sh
  curl -s $URL/health; echo
  ```
  → `"rate_limit":60`, and `torch_threads` 2.
- [ ] **GATE 4c: the limit holds, and a forged address doesn't beat it.** → sixty `200`, then `429`. Every call claims a different address in front; Cloud Run appends the real one, and the limiter reads the last.
  ```bash
  for i in $(seq 65); do curl -s -o /dev/null -w '%{http_code} ' -X POST $URL/polar -H 'content-type: application/json' \
      -H "X-Forwarded-For: 10.0.0.$i" -d @$HOME/m5w4/n0012.json; done; echo
  ```
  If all 65 are `200`, Cloud Run isn't appending the address the way I read it. Stop there and tell me: the limit is off in practice until we see what the container receives.
- [ ] **GATE 4d: the week's gate again, on revision 2.** Wait a minute first, or the gate itself gets a 429. → the same `worst` as Wednesday.
  ```bash
  sleep 60 && uv run scripts/check_api.py --url $URL
  gcloud run revisions list --service airfoil-surrogate --region us-west1
  ```

## Fri 20 Nov — write it down, merge, tag (1 h)

- [ ] **README.**
  1. Status line and the M5 row: done, tag `m5`, with the URL. The URL also goes on the first screen of the README.
  2. *Serving*: `scripts/deploy_cloudrun.sh` in the command block, and a **Deployment** paragraph: Cloud Run, us-west1, 2 vCPU, 1 GiB, one instance, asleep when idle; cold start ⟨median of three⟩ s; `check_api.py --url` worst ⟨…⟩ on ⟨date⟩; ⟨y⟩ ms of server time per polar.
  3. *Speed*: one sentence. The 86× compares both programs on the development machine; on Cloud Run's two vCPUs a polar takes ⟨y⟩ ms, and XFOIL was not timed there.
  4. *Known limitations*: replace "unauthenticated and unthrottled" with what is now true: unauthenticated; `/polar` limited to 60 calls a minute per address; one instance that sleeps and takes ⟨N⟩ s to wake; a page left open past the sleep ⟨what you saw⟩; a monthly spend cap that can pause the service until the 1st.
  5. *Environment*: gcloud CLI; the Google Cloud project, region and repository names.
- [ ] **`NOTES.md`:** the six decisions in a line each; Monday's two medians and the idle-tab result; what the sign-up asked for, its date, whether the spend cap was offered; the push time; the three guesses scored; `torch_threads` on Cloud Run; the 429 check; hours.
- [ ] **The data gate, before the merge this time.** → `10 passed`. `uv run pytest -m data`
- [ ] **Merge, deploy from `main`, tag.** The live revision's image then carries the tagged commit. → CI green; `git ls-remote --tags origin` lists `m5`.
  ```bash
  URL=$(gcloud run services describe airfoil-surrogate --region us-west1 --format 'value(status.url)')
  git add -A && git commit -m "m5w4: README and notes for the deployment" && git push
  git switch main && git merge --no-ff m5-deploy -m "m5: deployed to Cloud Run; rate limit; deploy script" && git push
  scripts/deploy_cloudrun.sh
  uv run scripts/check_api.py --url $URL
  git tag -a m5 -m "M5: the surrogate served: package, API, page, image, Cloud Run" && git push origin m5
  git branch -d m5-deploy && git push origin --delete m5-deploy
  ```

---

## If a day drops

- **The gate is Wednesday's**, and it needs Monday's gcloud install and Tuesday's account. Monday's two rehearsal runs can be skipped; then Wednesday reads `torch_threads` cold.
- **Thursday is the day that can go whole** (decision 5's veto). Friday then tags Wednesday's revision: skip the script, keep the hand-typed deploy command in the README, and the limitation stays "unthrottled".
- **Friday's write-up can slide to the weekend.** The tag goes on whatever is merged and deployed by Sunday.

## If you're ahead

- **The cost model with real numbers:** per visit, 2 × (measured cold start + page load + three computes) vCPU-s. How many visits do 180,000 vCPU-s buy? Beside last week's 6,000 to 36,000.
- **What a first page load weighs** (F12 → Network → *transferred*). Outbound data has its own meter: 1 GiB a month free in North America.
- **The count of close relatives** (training airfoils within 0.5 % chord) beside the closest-airfoil line, carried from week 3.

## Parked

- **Deploying from CI.** Needs a Google key as a GitHub secret and the models reachable from the runner, so it follows the public DVC remote (M6).
- **A shorter cold start.** Most of it is importing torch; week 2's size table already names the fix, a numpy forward pass (gate: `check_serving.py` at 1e-5). Keeping one instance warm instead costs ~$19 a month.
- **A page that survives the sleep** (if Wednesday shows it doesn't), a custom domain, a non-root user in the image.
- **From week 3, unchanged:** calibrating the band and the closest-airfoil distance against error; cm on symmetric sections; leak_check with the corrected distance; the convergence classifier; a custom α range on the page; a CI build step; everything parked earlier.

## After `m5`

- **M6, public release, due Sun 20 Dec** (the roadmap's last milestone): the repo public with a real README, the technical write-up with error analysis against NeuralFoil, a LinkedIn post linking both. Before the repo opens: the code license (still ⟨choose⟩ in the README), a public DVC remote, and a look through the git history for anything that shouldn't be public.
- If the call with Javier happens the week of the 23rd, the URL is the thing to send him beforehand.

## What to bring me

- **Before Monday's step:** your veto or OK on the six decisions (5 especially), and your three guesses.
- **Monday:** the two medians and `torch_threads` for runs A and B; the idle-tab result.
- **Tuesday:** whether the account is a Free Trial; whether *Spend cap enforcement* was offered; the push time.
- **Wednesday:** the deployed `/health`; `check_api.py`'s last two lines; the ten curl lines; the cold start; what the left-open page did.
- **Thursday:** the test count; the row of 200s and 429s.
- **Friday:** CI green; hours for the week.

## What I checked, and what I couldn't

**Checked.**
- The limiter and its six tests, on a stand-in app with your `api.py`'s structure (`create_app` with a lifespan, a plain-`def` `/polar`), under uvicorn 0.54.0, your version. Ruff clean under your rule set. The three curl loops above, against that stand-in.
- A Gradio page with your layout mounted at `/`, on Gradio 6.32.0 (yours is 6.31.0): no long-lived connection (`connect_heartbeat` false); `max_file_size="1mb"` accepted; behind `X-Forwarded-Proto: https` its links come out `https://` with uvicorn's defaults.
- uvicorn told to trust every proxy reports the *first* forwarded address, the one a caller can forge. So the limiter reads the header itself and takes the last.
- Every `gcloud` command and flag here against the CLI's own help (570) and the online reference (593).
- Prices, the free allowance, spend caps and the Free Trial terms, on Google's pages today.

**Couldn't.**
- Run anything on Cloud Run.
- See the Dockerfile. I've assumed its `CMD` is uvicorn on `0.0.0.0:8000`, which week 2's `docker run -p 8000:8000` implies.
- Find Google's own statement on `X-Forwarded-For` for a `run.app` address. The "last entry" rule comes from a community thread (30 Oct – 1 Nov 2026) with tests but no Google reply. GATE 4c is the check.
- Tell whether a spend cap can be set on a Free Trial account, or whether it counts the free allowance: Google's page says neither.
- Know whether you already have a Google Cloud account, or whether Fri 20 is a work day.

## Sources

- [Cloud Run pricing](https://cloud.google.com/run/pricing)
- [Spend cap budgets](https://docs.cloud.google.com/billing/docs/how-to/budgets-spend-caps)
- [Free Trial and Free Tier](https://docs.cloud.google.com/free) · [Free Trial FAQs](https://cloud.google.com/signup-faqs?hl=en)
- [`gcloud run deploy` reference](https://docs.cloud.google.com/sdk/gcloud/reference/run/deploy)
- [Cloud Run container contract](https://docs.cloud.google.com/run/docs/container-contract) · [concurrency](https://docs.cloud.google.com/run/docs/about-concurrency)
- [Install the gcloud CLI](https://docs.cloud.google.com/sdk/docs/install)
- [Artifact Registry: Docker quickstart](https://docs.cloud.google.com/artifact-registry/docs/quickstarts) · [pricing](https://cloud.google.com/artifact-registry/pricing)
- [Cloud Run: which client IP can I safely use for rate limiting?](https://discuss.google.dev/t/cloud-run-which-client-ip-can-i-safely-use-for-rate-limiting/409611) (community thread)
- [Gradio: queuing](https://www.gradio.app/guides/queuing) · [`mount_gradio_app`](https://gradio.app/docs/gradio/mount_gradio_app)

---

## Appendix A — `src/airfoil_surrogate/api.py`, five edits

**1. Imports.** Add `math`, `threading`, `time` and the two collections; `Depends` joins the FastAPI line.
```python
import math
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
```
```python
from fastapi import Depends, FastAPI, HTTPException, Request
```

**2. The limiter**, after the `__version__` block.
```python
class RateLimiter:
    """At most `limit` calls per `window` seconds from one client; limit 0 switches it off.

    A sliding window: each client's recent call times are kept, and the ones older
    than the window dropped. It lives in this process's memory, which is enough for
    one instance (the deployment runs with --max-instances 1)."""

    def __init__(self, limit: int, window: float = 60.0, clock=time.monotonic):
        self.limit, self.window, self.clock = int(limit), float(window), clock
        self.calls: dict[str, deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()              # /polar runs in worker threads

    def wait(self, key: str) -> float:
        """0.0, and the call is counted; or the seconds until this client may call again."""
        if self.limit <= 0:
            return 0.0
        now = self.clock()
        with self.lock:
            if len(self.calls) > 10_000:          # never grow without bound
                self.calls.clear()
            q = self.calls[key]
            while q and now - q[0] >= self.window:
                q.popleft()
            if len(q) >= self.limit:
                return self.window - (now - q[0])
            q.append(now)
            return 0.0


def client_key(request: Request) -> str:
    """Who is calling. Behind Cloud Run the socket's peer is Google's proxy, which
    appends the address it saw to X-Forwarded-For: the LAST entry is the one a
    caller cannot forge. With no proxy in front, the header is the caller's own and
    the limit is only as honest as they are."""
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.rsplit(",", 1)[-1].strip()
    return request.client.host if request.client else "unknown"
```

**3. `Health` gains one field**, after `torch_threads: int`:
```python
    rate_limit: int
```

**4. `create_app` takes the limit.** The signature becomes
```python
def create_app(model_dir: str | os.PathLike | None = None, rate_limit: int | None = None) -> FastAPI:
```
and after its `model_dir = …` line:
```python
    if rate_limit is None:
        rate_limit = int(os.environ.get("AIRFOIL_RATE_LIMIT", "0"))
    limiter = RateLimiter(rate_limit)

    def throttle(request: Request) -> None:
        """A dependency of /polar only: /health, /docs and the page are never limited."""
        wait = limiter.wait(client_key(request))
        if wait > 0:
            seconds = math.ceil(wait)
            raise HTTPException(
                status_code=429, headers={"Retry-After": str(seconds)},
                detail=f"more than {limiter.limit} polars a minute from this address; "
                       f"try again in {seconds} s")
```

**5. The two routes.** `/health` returns one more value, and `/polar` gets the dependency:
```python
            torch_threads=torch.get_num_threads(),
            rate_limit=limiter.limit,
```
```python
    @app.post("/polar", response_model=PolarResponse, dependencies=[Depends(throttle)])
```

One line for the module docstring, under the `AIRFOIL_MODEL_DIR` example:
```
    AIRFOIL_RATE_LIMIT=60 uv run uvicorn ...                  # at most 60 polars a minute per address
```

## Appendix B — `tests/test_api.py`

The import line becomes `from airfoil_surrogate.api import RateLimiter, create_app`. Then, at the end of the file:
```python
# --- the rate limit (M5 week 4) -------------------------------------------------

class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_rate_limiter_is_off_at_zero():
    rl = RateLimiter(0)
    assert all(rl.wait("a") == 0.0 for _ in range(1000)) and not rl.calls


def test_rate_limiter_is_per_client_and_its_window_slides():
    clock = FakeClock()
    rl = RateLimiter(3, window=60.0, clock=clock)
    assert [rl.wait("a") for _ in range(3)] == [0.0, 0.0, 0.0]
    assert rl.wait("a") == 60.0                  # the fourth call waits for the first to age out
    assert rl.wait("b") == 0.0                   # another client is not affected
    clock.t += 59.0
    assert rl.wait("a") == 1.0
    clock.t += 1.0
    assert rl.wait("a") == 0.0                   # the first call has left the window


def test_a_refused_call_is_not_counted():
    clock = FakeClock()
    rl = RateLimiter(1, window=10.0, clock=clock)
    assert rl.wait("a") == 0.0
    assert all(rl.wait("a") > 0 for _ in range(50))
    clock.t += 10.0
    assert rl.wait("a") == 0.0                   # hammering did not extend the wait


def test_polar_is_limited_and_health_never_is(model_dir, body):
    with TestClient(create_app(model_dir, rate_limit=3)) as c:
        assert c.get("/health").json()["rate_limit"] == 3
        codes = [c.post("/polar", json=body).status_code for _ in range(5)]
        assert codes == [200, 200, 200, 429, 429]
        r = c.post("/polar", json=body)
        assert r.status_code == 429 and 1 <= int(r.headers["retry-after"]) <= 60
        assert "3 polars a minute" in r.json()["detail"]
        assert all(c.get("/health").status_code == 200 for _ in range(20))


def test_the_limit_follows_the_last_forwarded_address(model_dir, body):
    """Cloud Run appends the caller's address to X-Forwarded-For, so entries a caller
    puts in front of it change nothing; a different last entry is a different caller."""
    with TestClient(create_app(model_dir, rate_limit=2)) as c:
        def call(xff):
            return c.post("/polar", json=body, headers={"x-forwarded-for": xff}).status_code
        assert [call("203.0.113.7"), call("203.0.113.7"), call("203.0.113.7")] == [200, 200, 429]
        assert call("1.2.3.4, 203.0.113.7") == 429
        assert call("9.9.9.9,203.0.113.7") == 429
        assert call("203.0.113.8") == 200


def test_no_limit_unless_asked(client, body):
    """The default app, as every other test here uses it: AIRFOIL_RATE_LIMIT unset, no limit."""
    assert client.get("/health").json()["rate_limit"] == 0
    assert {client.post("/polar", json=body).status_code for _ in range(70)} == {200}
```

## Appendix C — `scripts/deploy_cloudrun.sh`

```bash
#!/usr/bin/env bash
# Build the serving image from this commit, push it to Artifact Registry, deploy it to Cloud Run.
#
#   scripts/deploy_cloudrun.sh
#
# Needs: a clean tree, `dvc pull` done (models/ is copied into the image), Docker running,
# gcloud signed in with the project set, the `airfoil` repository in Artifact Registry.
set -euo pipefail

REGION=us-west1
SERVICE=airfoil-surrogate
PROJECT=$(gcloud config get-value project)
COMMIT=$(git rev-parse --short HEAD)
IMAGE=$REGION-docker.pkg.dev/$PROJECT/airfoil/$SERVICE:$COMMIT

# The image is tagged with the commit, so it has to BE the commit (the git_dirty rule, as in MLflow).
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "uncommitted changes: commit first, or the image is not $COMMIT" >&2
    exit 1
fi

docker build -t "$IMAGE" \
    --build-arg GIT_COMMIT="$COMMIT" \
    --build-arg MODELS_MD5="$(grep -m1 md5 models.dvc | awk '{print $NF}')" .
docker push "$IMAGE"

# One instance at most, asleep when idle; the port the image listens on; the /polar limit.
gcloud run deploy "$SERVICE" --image "$IMAGE" --region "$REGION" \
    --port 8000 --cpu 2 --memory 1Gi \
    --max-instances 1 --concurrency 20 \
    --set-env-vars AIRFOIL_RATE_LIMIT=60 \
    --allow-unauthenticated

gcloud run services describe "$SERVICE" --region "$REGION" --format 'value(status.url)'
```
