# Yale Scanning QC

Quality control for digitization scans, with models in the loop. The app sweeps
a scanning folder, flags bad scans with a small YOLO classifier, labels each
page's type, optionally transcribes handwriting, and turns every reviewer
verdict into training data for the next model version.

## Contents

- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Using the app](#using-the-app)
- [Command line](#command-line)
- [Training on a GPU](#training-on-a-gpu)
- [Saving models to HuggingFace](#saving-models-to-huggingface)
- [Windows scanning workstation](#windows-scanning-workstation)
- [Moving scans to the share](#moving-scans-to-the-share)
- [Project layout](#project-layout)
- [License](#license)

## How it works

1. **Pass.** A daily scheduled pass (or **Run pass now** in the UI) sweeps the
   monitored folders for images that have never been processed and records
   every result in a local SQLite database (`data/qc.db`).
2. **Versioned batches.** Each pass records exactly which model versions it
   ran with, so it can be re-run after retraining and compared.
3. **Two models.** A binary classifier decides `bad_scan` / `no_bad_scan`.
   A second model labels the page type (blank page, handwriting, photograph,
   typed text, plus any custom types you add).
4. **Transcription (optional).** Pages of the chosen types are transcribed by
   the backend selected in Settings: local OCR (kraken), a local or served
   vision-language model, an SGLang server, or Vertex AI Gemini.
5. **Review.** A reviewer works through flagged scans. Every verdict is stored
   as a labeled example. The watched folder is treated as a staging area, so
   the scans the model got wrong are copied into the app's own store.
6. **Retrain.** The Training page builds a versioned dataset from the
   accumulated verdicts, fine-tunes a new model version, registers it, and
   (optionally) activates it.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and git. uv installs the right
Python (3.13, pinned in `.python-version`) and every dependency for you.

**1. Install uv** (skip if you already have it)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**2. Clone the repository**

```bash
git clone https://github.com/project-lux/yale-scanning-qc.git
```

```bash
cd yale-scanning-qc
```

**3. Install dependencies**

```bash
uv sync
```

**4. Create your `.env`**

```bash
cp .env.example .env
```

Open `.env` and set `ADMIN_USERNAME`, `ADMIN_PASSWORD`, and a long random
`SECRET_KEY`. The app will not start without `ADMIN_PASSWORD`. The remote GPU
settings in that file are optional and can stay as they are.

**5. Launch the app**

```bash
uv run yale-qc serve
```

Then open <http://127.0.0.1:5000> and sign in with the credentials from your
`.env`.

On first launch the app downloads two starter models (about 9 MB) from
[yale-cultural-heritage/yale-scanning-qc](https://huggingface.co/yale-cultural-heritage/yale-scanning-qc)
on HuggingFace, so it can flag bad scans and label page types straight away.
No HuggingFace account is needed for this. Without a network connection it
falls back to untrained base weights until you train a model.

Useful variations:

| Goal | Command |
| --- | --- |
| Use another port (macOS often reserves 5000 for AirPlay) | `uv run yale-qc serve -p 5057` |
| Make it reachable from other machines on the network | `uv run yale-qc serve --host 0.0.0.0` |
| Debug mode | `uv run yale-qc serve --debug` |

To update later, run `git pull` followed by `uv sync`.

## Using the app

| Page | What it is for |
| --- | --- |
| **Projects** | Point the app at scanning folders, run passes, and review flagged scans. |
| **Records** | Search and export everything the app has processed. |
| **Training data** | Browse and correct the labeled examples that feed retraining. |
| **Training** | Start a training run and watch loss and accuracy live; activate model versions. |
| **Settings** | Schedule, page types, transcription backend, training options, and the Slurm cluster connection. |

## Command line

Everything runs through `uv run yale-qc <command>`.

| Command | What it does |
| --- | --- |
| `serve` | Run the web app (includes the daily scheduler). |
| `run-batch` | Run one QC pass over the monitored folders now. |
| `retrain --role badscan --epochs 50` | Retrain the bad-scan model from reviewer feedback. |
| `retrain --role pagetype` | Retrain the page-type model. |
| `models` | List registered model versions. |
| `activate-model <id>` | Activate a specific model version. |
| `train-server` | Run the companion GPU training and inference server. |

Run `uv run yale-qc --help` for the full list, including the older dataset
download and augmentation commands.

## Training on a GPU

Training runs locally by default. Two optional backends move it to a GPU
machine.

### Slurm cluster

Set this up in **Settings → Slurm cluster**:

- Choose an alias from your `~/.ssh/config`, or enter a host name or IP
  address, user name, and port.
- Click **Connect** and type your password. The app keeps one shared SSH
  connection open, checks it regularly, and asks for the password again only
  when the connection has to be reopened. The password is never saved.
- Set the job options: partition, GPUs, time limit, CPUs, memory, and a
  working directory. The working directory must be on storage that every
  compute node can see.

With the cluster switched on, **Start training** uploads the dataset, submits
an `sbatch` job, follows the queue and each epoch live, and downloads the
trained weights. On first use the app builds a Python environment with
`ultralytics` in the working directory.

### Companion GPU server

A self-contained training and inference server (`src/train_server.py`) can run
on a GPU box, with the app reaching it directly or through an SSH tunnel it
opens itself. Configure it with the `SPARK_*` and `TRAIN_SERVER_*` values in
`.env`. See [trainer/README.md](trainer/README.md) for deployment.

If both are configured, the Slurm cluster is used for training.

## Saving models to HuggingFace

As reviewers correct the models, each install trains its own improved
versions. To keep them off the machine, link a HuggingFace repository to each
model in **Settings → HuggingFace**:

1. Paste an access token with write permission (create one at
   <https://huggingface.co/settings/tokens>) and click **Connect**. The token
   is stored as the machine's HuggingFace login, the same place
   `hf auth login` puts it, and not in the app's database. Setting `HF_TOKEN`
   in the environment works too.
2. Enter a repository (`owner/name`) for the bad-scan model and one for the
   page-type model. A repository is created on first save, private by default.
3. On the **Training** page, click **Save** next to any model version. Or tick
   **Save every newly trained version automatically** in Settings.

Each save uploads `model.pt` and a `model.json` description, and tags the
commit with the version name.

Maintainers can refresh the shared starter models from the currently active
versions with `uv run yale-qc publish-starters`.

## Windows scanning workstation

`start-qc.bat` at the project root launches the server on a Windows machine.
It:

1. Detects the machine's LAN IPv4 address.
2. Writes the access URL to `logs\server-url.txt`.
3. Captures all server output in `logs\qc-YYYYMMDD_HHMMSS.log`.
4. Runs `uv run yale-qc serve --host 0.0.0.0 --port 5000`.

Double-click it, or run it from `cmd` inside the project folder. Then open
`logs\server-url.txt` for the URL (for example `http://192.168.1.42:5000`) and
connect from any machine on the same network.

<details>
<summary><strong>Start automatically when Windows boots (Task Scheduler)</strong></summary>

1. Press <kbd>Win</kbd> + <kbd>R</kbd>, type `taskschd.msc`, and press Enter.
2. Click **Create Task…** (not "Create Basic Task").
3. **General** tab:
   - Name: `Yale Scanning QC`
   - Select **Run whether user is logged on or not**
   - Check **Run with highest privileges**
4. **Triggers** tab → **New…** → Begin the task: **At startup**.
5. **Actions** tab → **New…**:
   - Action: **Start a program**
   - Program/script: `C:\path\to\yale-scanning-qc\start-qc.bat`
   - Start in: `C:\path\to\yale-scanning-qc` (required, or `uv` will not find
     `pyproject.toml`)
6. **Conditions** tab: uncheck **Start the task only if the computer is on AC
   power**.
7. **Settings** tab:
   - Check **If the task fails, restart every: 1 minute** (3 attempts)
   - Uncheck **Stop the task if it runs longer than**
   - Click OK and enter the password of an account that can read your
     scanning folders.
8. Reboot. Open `logs\server-url.txt` for the URL and sign in with the
   credentials from `.env`.

If the server does not start, the latest `logs\qc-*.log` has the full output.

</details>

## Moving scans to the share

`move-scans-to-share.bat` replaces the manual end-of-shift move from the
scanning workstation to the network share. It:

1. Checks that the destination share is reachable, and stops before moving
   anything if it is not.
2. Moves image files only (`.tif`, `.tiff`, `.jpg`, `.jpeg`, `.png`, and common
   RAW types). Other files are never touched.
3. Uses `robocopy /MOV`, so a file is deleted from the source only after a
   verified copy exists at the destination.
4. Logs to `logs\move-YYYYMMDD_HHMMSS.log` and pauses so the operator can
   confirm the result.

<details>
<summary><strong>One-time setup</strong></summary>

1. Open `move-scans-to-share.bat` in Notepad and confirm the two lines near
   the top:

   ```bat
   set "SOURCE=%USERPROFILE%\Desktop"
   set "DEST=Y:\AI Project"
   ```

   - `SOURCE`: where scans are saved. Change it if they go in a subfolder,
     for example `%USERPROFILE%\Desktop\Scans`.
   - `DEST`: the Windows path to the share, as a mapped drive letter or a full
     UNC path. Check **This PC** in File Explorer to confirm the letter.
2. Create a Desktop shortcut: right-click the file → **Create shortcut**, then
   drag the shortcut to the Desktop.
3. Test it once with a single throwaway image before relying on it.

If something looks wrong, the latest `logs\move-*.log` lists any files that
failed to copy and were therefore left in place.

</details>

## Project layout

```
src/
├── app.py            Flask app, sign-in, core API
├── cli.py            yale-qc command line
├── pipeline.py       QC pass: inference, page types, transcription
├── retrain.py        Dataset snapshots and retraining
├── cluster.py        Slurm over a shared SSH connection
├── slurm_job.py      The training run executed inside a Slurm job
├── remote.py         Client for the companion GPU server
├── train_server.py   Companion GPU server
├── web/              Blueprints for the project-centric interface
├── templates/        Jinja templates
└── static/           CSS and JavaScript
trainer/              Deployment files for the companion GPU server
data/                 Database, datasets, kept scans (created at runtime)
models/               Model registry (created at runtime)
```

## License

[MIT](LICENSE)
