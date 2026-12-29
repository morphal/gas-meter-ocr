# Gas meter OCR

[![image](https://github.com/morphal/gas-meter-ocr/actions/workflows/image.yml/badge.svg)](https://github.com/morphal/gas-meter-ocr/actions/workflows/image.yml)

Reads the LCD of a gas meter with a cheap network camera and publishes the value to MQTT and Home Assistant.

The goal is to never publish a wrong number. A reading is published only after the next frame confirms it. The value
can't jump further than the meter's maximum flow allows, and when the picture is bad, the value simply waits.

<img src="docs/images/overlay.jpg" width="560" alt="Gas meter photo with the located display outlined in red and each digit in a green box">

- Finds the display in every frame, so the camera can move a little.
- Runs on a CPU without a neural network, training or a cloud service. One frame takes less than 0.2 s on a PC. See
  [how recognition works](#how-recognition-works).
- Works with any camera that serves a JPEG snapshot or an MJPEG stream over HTTP.
- Creates its Home Assistant entities by itself and works with the Energy dashboard.
- Keeps the frames and a log, so any published value can be checked against its photo.

**Supported meter.** The shipped calibration is for the Grand 6 (Гранд-6): seven digits, `1234.567` m³, maximum flow
6 m³/h. Another meter with a seven-segment LCD needs its own [calibration](#calibration) and probably changes to the
reader configuration. Only the Grand 6 has been tested.

**Results so far.** In a 19.7-hour run on a real meter with one frame per minute, 1092 of 1181 cycles published a value.
All 1092 matched their photos, and the longest gap between values was 6 minutes. This is one meter with one camera and
constant lighting, so check your own setup with a [trial run](#trial-run).

## Quick start

You need Docker with Compose, a camera that can see the display, and optionally an MQTT broker. The image is built for
`amd64` and `arm64`. 32-bit Raspberry Pi OS is not supported.

1. Create a folder with the two files from this repository:

   ```sh
   mkdir gas-meter-ocr && cd gas-meter-ocr
   curl -fsSLO https://raw.githubusercontent.com/morphal/gas-meter-ocr/main/compose.yaml
   curl -fsSL -o .env https://raw.githubusercontent.com/morphal/gas-meter-ocr/main/.env.example
   mkdir data && sudo chown 10001 data    # the container runs as uid 10001
   ```

2. Edit `.env`. Set `METER_CAMERA_URL`, and `METER_MQTT_HOST` if you have a broker.

3. Check one frame:

   ```sh
   docker compose run --rm meter-ocr fetch --out /data/first.jpg
   docker compose run --rm meter-ocr read /data/first.jpg
   ```

   `status` should be `ok` and `value_text` should match the display in `data/first.jpg`. If not, see
   [Calibration](#calibration).

4. Start it:

   ```sh
   docker compose up -d
   docker compose logs -f
   ```

   The first value appears after two frames agree, about two minutes with the default interval.

To update, run `docker compose pull && docker compose up -d`.

### Add it to an existing Compose stack

```yaml
services:
  meter-ocr:
    image: ghcr.io/morphal/gas-meter-ocr:latest
    container_name: meter-ocr
    restart: unless-stopped
    env_file: ./meter-ocr/.env
    volumes:
      - ./meter-ocr/data:/data
    read_only: true
    tmpfs:
      - /tmp
    cap_drop:
      - ALL
    security_opt:
      - no-new-privileges:true
    stop_grace_period: 30s
```

If the broker runs in the same stack, put both services on the same network and set `METER_MQTT_HOST` to the broker's
service name, for example `mosquitto`. Run only one poller per data folder.

### Image tags

`latest` follows `main`. Every build also has a `sha-<commit>` tag, and releases have version tags. Pin one of those if
you don't want automatic changes.

## Camera

Any URL that returns a fresh JPEG works. Mount the camera firmly and avoid reflections on the glass. The display should
be at least 150 px wide in the picture; it is about 270 px in the tested setup.

For an ESP32-CAM with the [AI-on-the-edge-device](https://github.com/jomjol/AI-on-the-edge-device) firmware, use:

```
METER_CAMERA_URL=http://<camera-ip>/capture_with_flashlight
```

Don't use its `/img_tmp/*.jpg` files. They change only when the firmware runs its own cycle, so the poller would get the
same picture twice and count that as a confirmation.

If the camera is behind a VPN, the Docker host needs a route to it. If the container can't use that route, try
`network_mode: host` on Linux.

## Home Assistant

With MQTT discovery enabled, a **Gas meter** device appears by itself:

| Entity | Meaning |
|---|---|
| Gas | last accepted value, m³ |
| Status | reader status of the last frame |
| Confidence | confidence of the last frame, % |
| Last good reading | time of the last accepted value |

To track consumption, open **Settings → Dashboards → Energy**, add a gas source and choose the **Gas** entity.

If the camera fails, the last value stays, because an old total is still the best one available. To notice a problem,
create an alert for **Last good reading** older than an hour.

The entity uses `state_class: total`, because a correction can lower the value. With `total_increasing`, Home Assistant
may take such a drop for a meter reset. You can change it with `METER_HA_STATE_CLASS`.

### MQTT topics

| Topic | Content |
|---|---|
| `meter_ocr/gas/value` | accepted value as plain text, `1234.567` |
| `meter_ocr/gas/diag` | JSON details, every cycle |
| `meter_ocr/gas/availability` | `online` or `offline` |

All topics are retained. If the broker is down, polling continues and the newest value is sent after reconnecting.
Values from the time in between are only in the log.

### Grafana

[`grafana/gas-meter.json`](grafana/gas-meter.json) is a dashboard with the current reading, consumption and cost per
hour, day, week and month. It needs:

- Home Assistant data in an InfluxDB 2 bucket named `home_assistant`, queried with Flux;
- Grafana 13 with the Business Charts plugin (`volkovlabs-echarts-panel`).

Replace `YOUR_INFLUXDB_DATASOURCE_UID` with the UID of your data source. Create an empty dashboard, open
**Edit as code**, choose JSON and paste the file. Then set the variables `gas_entity` (the entity ID without `sensor.`)
and `gas_price`. The currency is BYN and the time zone is UTC+3; both are written in the panels, so change them there.

## Configuration

All settings are environment variables. [`.env.example`](.env.example) lists them with comments.

| Variable | Default | Meaning |
|---|---|---|
| `METER_CAMERA_URL` | required | `http` or `https` address of the snapshot or MJPEG stream |
| `METER_CAMERA_USER`, `METER_CAMERA_PASSWORD` | empty | basic or digest authentication |
| `METER_CAMERA_TLS_VERIFY` | `1` | `0` allows a self-signed certificate |
| `METER_INTERVAL_S` | `60` | seconds between frames, 5 to 142.5 |
| `METER_FETCH_TIMEOUT_S`, `METER_FETCH_MAX_BYTES` | `15`, `16777216` | limits for one download |
| `METER_MJPEG_SKIP` | `1` | MJPEG frames to skip before the one that is used |
| `METER_MQTT_HOST` | empty | broker; empty means log only |
| `METER_MQTT_PORT` | `1883`, or `8883` with TLS | broker port |
| `METER_MQTT_USER`, `METER_MQTT_PASSWORD` | empty | broker login |
| `METER_MQTT_TLS`, `METER_MQTT_CA_FILE` | `0`, empty | TLS and your own CA file |
| `METER_MQTT_BASE_TOPIC`, `METER_HA_PREFIX` | `meter_ocr/gas`, `homeassistant` | topic prefixes |
| `METER_DEVICE_ID`, `METER_DEVICE_NAME` | `gas_meter`, `Gas meter` | the device in Home Assistant |
| `METER_HA_STATE_CLASS` | `total` | or `total_increasing` |
| `METER_DATA_DIR` | `./data`, `/data` in the image | frames, log and state |
| `METER_CONFIG` | built in | your own calibration, path to `config.json` |
| `METER_SAVE_FRAMES` | `all` | `all`, `problem` or `none` |
| `METER_FRAMES_MAX_MB`, `METER_MIN_FREE_MB` | `2000`, `200` | disk limits for saved frames |
| `METER_LOG_MAX_MB` | `50` | size limit for `log/reads.jsonl` |
| `METER_REF_MAX_AGE_S`, `METER_CONFIRM_MAX_GAP_S`, `METER_VERIFY_MAX_S`, `METER_CONTRADICT_N`, `METER_CONTRADICT_SPAN_S` | `900`, `300`, `21600`, `5`, `1800` | [acceptance rules](#how-a-value-is-accepted) |
| `METER_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR` |

- **Passwords.** In `.env`, put a value with `$` or `#` in single quotes: `METER_MQTT_PASSWORD='pa$s#word'`. Plain
  `docker run --env-file` keeps the quotes, so leave them out there. Passwords are never written to the log.
- **Longer intervals.** `2 × METER_INTERVAL_S + METER_FETCH_TIMEOUT_S` must not exceed `METER_CONFIRM_MAX_GAP_S`, or the
  poller refuses to start. You can raise `METER_CONFIRM_MAX_GAP_S` and `METER_REF_MAX_AGE_S`, but wider windows make the
  checks weaker.

## How recognition works

**There is no trained model.** The reader uses classic image processing (OpenCV) and the known shape of seven-segment
digits. Nothing has to be trained, and the only thing to label is one photo of your meter, see
[Calibration](#calibration).

<img src="docs/images/digits.png" width="560" alt="The straightened display and the seven digits cut from it">

1. **Find the display.** Two methods look for the four corners of the glass:
   - *Contour:* find the white dial, then the area inside it that has the colour of the glass.
   - *Template:* match ORB feature points (printed text, logo) with the calibration photo and transfer the corners marked
     there. This works even when glare changes the colour of the glass.

   If both find the display but their corners differ by more than 3 % of its width, the contour result is not trusted.
2. **Straighten it.** The display is warped to a flat 352×112 image, and local contrast is raised (top picture).
3. **Cut the digits.** The slant of the digits is removed, and a grid of seven equal cells is shifted and scaled until the
   lines between the cells hold the least ink. Each cell becomes a 20×32 image (bottom picture).
4. **Recognise each digit.** The reader measures how dark each of the seven segments is and compares the result with the
   patterns of 0–9 and a blank cell. The closer the match, the higher the probability. If nothing is close, the class
   is `other`.
5. **Put the number together.** Without a last value, the most probable digit in each position is taken, and the
   confidence is the product of the seven probabilities. With a last value, only numbers the meter could have reached
   since then are compared, and the confidence shows how clearly the best one wins. At one frame per minute there are
   about 120 such numbers instead of ten million.
6. **Check for contradictions.** Glare, digits that don't fit the last value and weak digits lower the status to
   `low_confidence` or `reference_conflict`.

The confidence is a score for comparing readings, not a measured probability: 90 % doesn't mean that exactly 9 of 10
such readings are correct.

More details are in [docs/design.md](docs/design.md).

### Optional neural network

Step 4 can be replaced with a small convolutional network in ONNX format (`"classifier": "cnn"` and `cnn_model_path` in
the reader's `config.json`). **No trained model is included**, and the training script
[`tools/train_cnn.py`](tools/train_cnn.py) is an untested starting point. The Docker image doesn't contain ONNX Runtime;
install the `cnn` extra to use it.

Training needs labelled 20×32 digit images, one folder per class: `0` to `9`, `blank` and `other`. The reader can
collect them from frames it reads with at least 99 % confidence:

```sh
meter_ocr read frame.jpg --dataset-dir dataset
```

It skips digits with glare and uses its own answers as labels. So check the folders by eye, and add difficult and
unreadable digits by hand, because those are the ones it leaves out.

## How a value is accepted

1. **Two frames must agree.** The second reading must be equal to the first or higher by no more than the maximum flow
   allows in that time. The first of the two is then published, so values arrive one cycle late.
2. **The last value helps to read the next one.** Only values the meter could have reached since then are considered.
   Without an accepted reading for 15 minutes, this help is switched off and rule 1 starts again.
3. **Contradictions need more proof.** A value that is lower than the last one or too high is accepted only after five
   agreeing readings over 30 minutes.
4. **Old assumptions expire.** If no frame has confirmed all digits independently for 6 hours, the last value is no
   longer used as help.

Each cycle in the log has one of these decisions:

| Decision | Meaning |
|---|---|
| `accepted` | a new value was published |
| `unchanged` | the same value was confirmed |
| `pending` | waiting for the next frame to confirm |
| `no_value` | the frame gave no usable reading |
| `fetch_error` | no picture from the camera |
| `read_error` | the reader failed on this frame |

And the reader gives each frame a status:

| Status | Meaning |
|---|---|
| `ok` | read with at least 90 % confidence |
| `low_confidence` | read, but not used |
| `reference_conflict` | the picture contradicts the last value, which is then dropped as help |
| `not_a_reading` | blank display, test pattern or something other than the volume |
| `display_not_found` | no display in the picture |
| `bad_input` | not an image, or too small |

### Limits

- A misread that repeats on every frame, for example from a fixed reflection on one digit, is not detected. Fix the
  lighting first.
- With long glare, the value stops changing instead of showing a guess.
- The rollover from `9999.999` to `0000.000` is not supported.

## Calibration

Calibration tells the reader what your meter looks like. It uses **one photo on which you mark the display**. The image
comes with a calibration for the Grand 6. Try it first: if the check below looks right, you don't need your own.

### Check

```sh
meter_ocr fetch --out first.jpg --env-file .env
meter_ocr read first.jpg --debug-dir dbg
```

In `dbg/overlay.png`, the red outline should follow the edge of the glass, and each green box should hold one digit, as in
the photo at the top of this page. `dbg/digit_0.png` to `digit_6.png` should each show one whole digit.

### Mark the display

Take a sharp photo without glare. Open it in any image editor that shows the cursor position in pixels and write down
the four **corners of the glass**, not of the digits. The order is top left, top right, bottom right, bottom left as you
read the display, even if the photo is tilted.

```sh
meter_ocr calibrate first.jpg --corners "222,164 505,257 486,332 201,236" --out data/calibration
meter_ocr read first.jpg --config data/calibration/config.json --debug-dir dbg
```

The corners in this example belong to `tests/data/sample_frame.png`. `calibrate` prints a warning if it can't find the
glass by its colour.

If the outline is right but the green boxes are not, also describe the row of digits. Measure it in
`dbg/rectified.png`, which is always 352×112 pixels, and give fractions of its width and height:

| Option | What to measure | Grand 6 |
|---|---|---|
| `--layout left,right,top,bottom` | left edge of the first digit cell ÷ 352, right edge of the last cell ÷ 352, top and bottom of the digits ÷ 112 | `0.258,0.947,0.12,0.965` |
| `--digit-width` | width of a digit such as 0 or 8 ÷ width of its cell | `0.72` |
| `--n-digits` | number of digit positions | `7` |

A cell is the distance from one digit to the same point of the next one.

Finally, set `METER_CONFIG=/data/calibration/config.json` in `.env` and restart the container.

### What calibration changes

| File | Content | If it is wrong |
|---|---|---|
| `reference.png`, `reference.json` | your photo and the marked corners | the template method finds the display in the wrong place or not at all |
| `glass.json` | colour range of the glass compared with the dial, and the colour channel with the best contrast | the contour method misses the display or cuts off its edge |
| `layout.json` | where the digits are on the glass | digits are cut off or two share a box |
| `config.json` | limits and thresholds, shape of the display | see below |

Calibration doesn't teach the reader new digit shapes. It only affects where it looks. A poor calibration usually leads to
more `low_confidence` and `display_not_found` frames, so values arrive less often.

Calibrate again if you replace the meter or the camera, or if the angle or the lighting changes a lot. Small shifts of the
camera are fine.

For another meter, also edit these values in your `config.json`: `decimals` (digits after the point) and `qmax_m3h` (the
maximum flow printed on the meter). `qmax_m3h` decides how fast the value may grow, so a value that is too low blocks
correct readings, and one that is too high weakens the check.

These commands use a local [installation](#development). In Docker, write `docker compose run --rm meter-ocr` instead of
`meter_ocr`, leave out `--env-file` and keep all files under `/data`.

## Trial run

Before you trust the numbers, run for some days with `METER_SAVE_FRAMES=all`. This takes about 70–150 MB per day at one
frame per minute. Then check `data/log/reads.jsonl`:

- compare `reading.value` with the picture in `frame`;
- compare `accepted_value` with the picture in `accepted_frame`, which is usually the previous one.

Afterwards you can set `METER_SAVE_FRAMES=problem` to keep only the frames that need attention.

Your photos may show the meter's serial number. Cover it before you share them.

## Development

Python 3.11 or newer:

```sh
python -m venv .venv
. .venv/bin/activate                # Windows: .venv\Scripts\activate
pip install -c constraints.txt -e ".[dev]"
pytest -q
```

The tests need no camera, broker or Docker. They take several minutes because of two large image sweeps; two `xfail`
results are expected and mark a [known limit](docs/design.md#known-limits).

| Command | Does |
|---|---|
| `meter_ocr read frame.jpg` | reads one file, prints JSON |
| `meter_ocr read frame.jpg --ref 1234.560 --ref-age 60` | the same with the last value and its age in seconds |
| `meter_ocr fetch --out frame.jpg --env-file .env` | saves one camera frame |
| `meter_ocr poll --once --env-file .env` | runs one cycle |
| `meter_ocr poll --env-file .env` | runs the poller |
| `meter_ocr synth --value 1234.567 --out frame.png` | draws a synthetic frame |

To build the image locally, run `docker build -t gas-meter-ocr .`. On every push to `main`, GitHub Actions runs the tests,
reads the sample photo inside the new image and publishes it to `ghcr.io/morphal/gas-meter-ocr`.

## License

[MIT](LICENSE)
