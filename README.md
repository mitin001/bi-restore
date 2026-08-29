# Restoration of background instrumentals repeatedly heard in broadcasts

Восстанавливаем утраченную музыку из [Необъяснимо, но факт].

[Необъяснимо, но факт]: https://web.archive.org/web/20121017004105/http://nnf.tnt-online.ru/video.html
[НЛО: секс-миссия]: https://web.archive.org/web/20140309043420/http://nnf.tnt-online.ru/s01e16
[ННФ]: https://web.archive.org/web/20121017004105/http://nnf.tnt-online.ru/video.html
[ufosex/016-00_29.mp3]: https://writecomments.com/nnfbi/ufosex/016-00_29.mp3
[links.txt]: ./links.txt

## Step 1: get the audio of the relevant broadcasts

The BIs of interest are scattered across 149 episodes of [ННФ].

The exact sources of each episode used here are in [links.txt].

## Step 2: remove the voiceovers

```shell
python3 generate_hq_stems.py 001.mp3 # similarly for all other episodes
```

This produces 001.hn.wav (high-quality nonvocal stem of episode 1), etc.

## Step 3: split each episode into relevant fragments

The prolog of episode 16 ([НЛО: секс-миссия]) begins at 29s with a BI of interest
(codenamed ufosex), so we save it as [ufosex/016-00_29.mp3].

Similarly for all other BIs, grouped by their codenames and listed at https://writecomments.com/nnfbi

A convenient way to quickly find where the BIs begin and end is to open the nonvocal stem
in Audacity, click the three dots menu in the track header panel on the left side of the audio track,
then select Spectrogram. The following spectrogram settings work well when we zoom in to have a tick per 1s:

* Scale: Mel
* Min Frequency (Hz): 1
* Max Frequency (Hz): 2000
* Gain (dB): 20
* Range (dB): 80
* High boost (dB/dec): 0
* Scheme: Color (Roseus)
* Algorithm: Frequencies
* Window size: 2048
* Window type: Hann
* Zero padding factor: 2

## Step 4: restore the BIs

```shell
python3 combine.py ufosex -o ufosex.wav
# similarly for other BIs
```

combine.py will align the fragments and stitch them together.

If you've been saving your fragments as .mp3, convert them to .wav first.

combine.py also generates an .lof file you can open in Audacity to see which tracks have been used in the reconstruction
and at which positions. This is useful to identify tracks that only contribute noise and need to be trimmed/completely excluded.
