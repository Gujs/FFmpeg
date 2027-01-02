# ptvencoder version history

Per-release notes, extracted verbatim from the `ptvencoder.c` header on 2026-07-03
(the in-code block had grown to ~190 comment lines). **Add new release notes HERE,**
keep only the current `PTVENCODER_VERSION` define in the source. This file is part of
the v2 `0001` patch (additive, travels with the source to the build box).

## 2.4.3-pre2 — a source that sends only its tables is waited for (T-746)

- **T-746** (side effect of T-702, 2.4.3-pre1 only) A start on a source that sends its tables but no picture and no sound exited after
  300 s ("packets flowing but no usable video"), again and again until the picture came (REDE_GOSPEL 2027-01-01). Such a source counts
  as absent now, as in 2.4.2: the start waits. Picture packets that cannot be used (scrambled, damaged) still end it after 300 s.

## 2.4.3-pre1 — the sound stays where it belongs (T-735), a mosaic cell comes back with other streams (T-710)

- **T-735** A joint step back of picture and sound under 1 s, the sound by another amount than the picture: the difference was erased on
  the sound at once (T-476, since 2.2.1). Where the source had LOST sound at that step its labels were true, and the sound was early
  for good with `lipsync=+0ms` (AlrightTV 2026-12-31: 352 ms). From 60 ms the labels now go out as sent and the sound's place against
  the pictures decides ("to be checked against the pictures"): "no relabel (sound lost or late)", or "a relabel, repaired on the
  stream" after about 7 s, `lipsync=--` until then. Below 60 ms, and with `PTV_AFS=0`, as before.
- **T-710, T-707** A mosaic cell whose source comes back from an outage with other streams (one more, one less, another order, other
  PIDs or codecs) takes it again; it stayed on bars until a restart. Where the order of 2.4.2 fits it is taken as before.
- **T-730** The sound of a cell no longer stays silent when its source comes back on another clock and changes its sound's format within
  a few seconds.
- **T-726** Packets from before an outage are no longer sent ahead of the returned source (they could hold picture and sound back for
  10 to 28 s).
- **T-702** One look at a source ends by the clock, also when it sends tables only and no picture or sound.

## 2.4.2 — release (= 2.4.2-pre4)

Same running code as 2.4.2-pre4: only the version and these notes change. 2.4.1 was not released; what its pre-releases brought is
in here. Against 2.4.0 (details in the 2.4.1-pre1 .. 2.4.2-pre4 sections):
- a start without ffprobe, and without a source (opt-in in the launcher, per channel)
- the sound follows an ad break on other PIDs also when its track is mapped by rule (T-725; nine patches, 0009 is new)
- better pictures at the same bitrate: the encoder is told the GOP length it gets (T-714)
- far fewer repeated pictures on a source whose time stamps run slow (T-713); a copied AC-3 track without a hole after an outage (T-722)
- `lipsync=--` ends when the sound is back at its place (T-668)
- the loudness filter remembers a channel's level (T-715) and needs less CPU (T-721)
- a mosaic slot no longer stays on bars when a read timeout falls into the reopen that succeeds (T-708)
Known: a mosaic slot whose source comes back from an outage with other streams can stay on bars until a restart (T-710, T-707; fixed
in 2.4.3).

## 2.4.2-pre4 — sound at ad breaks on other PIDs, tracks mapped by rule (T-725)

- **T-725** An ad break that moves the whole programme to other PIDs could leave a track mapped by rule (`-map 0:a:langs`, `0:a:main`,
  the start without ffprobe) without the programme's sound for hours (Western_Bound_Int: 14 of 24 h). Two causes. The clip's program
  table is on a PID of its own with the same version number, so on the way back FFmpeg's TS reader took the programme's unchanged
  table for one already read (new patch 0009, libavformat). And the rule bound the clip's PID ahead of the take-over that follows
  picture and sound together, 13 s without sound per break. The rule now waits for that take-over, at most 10 s.
- **T-725** Tracks mapped by number too: the second of two breaks a few seconds apart, and a clip whose sound starts up to 0.5 s before
  the programme's ends, are followed (silent before: ~13 s, ~7 s).
- A PID that feeds a track and changes its codec no longer sends the other codec into that track's decoder.

## 2.4.2-pre3 — a lip sync reading that comes back (T-668), cheaper loudness (T-721)

- **T-668** `lipsync=--` no longer stays until the next reopen after a step of the sound's labels that could not be answered (sound
  without a steady place over seconds: big PES, a slow muxer). The sound's place is taken minute by minute: at the place of the last
  5 minutes before the step for 5 minutes in a row, the reading comes back ("back at its place from before it for 5 min"). Only the
  status changes: labels stay as sent, nothing is repaired. A source whose place moves from minute to minute, or was not known
  before the step, keeps `--`.
- **T-721** The loudness filter needs about 76 % less CPU with FFmpeg master from 2026-12-30 (`80a550d31f`): it adds up each 100 ms once.
  The sound is the same. No change of ours.

## 2.4.2-pre2 — fewer repeated pictures on a slow source (T-713)

- **T-713** Far fewer repeated pictures on a source whose time stamps run 1-1.5 % slow (Greater_Love_TV: ~40 in 14 min after a
  start). The output slowed by 0.05 % per picture missing from the buffer and at most 1.5 %, which it reached only with the buffer
  empty. It now slows by up to 2 %, reached with half of the base buffer left, at any frame rate.
- **T-722** A copied AC-3 / E-AC-3 track after an outage: the silence that fills it now reaches the first real packet, a gap of
  about 60 s at most (was 3 s). It stopped where the outage ended when more than 3 s were missing: a hole of 3 s in the track, and the picture held up to
  1.7 s for it. 2.9 s are normal there; the slower output before the outage (T-713) made it more than 3 s in 4 of 6 runs.

## 2.4.2-pre1 — better pictures at the same bitrate (T-714)

- **T-714** The video encoder is told the GOP length it gets (one picture more, so that its own key frame never falls on a forced one). Since 2.2.0 (T-426) ptvencoder places every key frame itself, on the
  same pictures in every rung, and told the encoder "endless" so that it adds none of its own. NVENC plans its bits by that number: B
  frames got too many, key frames and P frames too few. Measured on an A16 at 720p, 3.8 Mb/s: two single channels +0.7 and +0.8 dB
  PSNR, a 2x2 mosaic +3.3 dB (worst picture +4.7 dB), the level of the builds before 2.2.0. The key frames stay where they were.
- A key frame picture that is dropped before one encoder: the next picture becomes the key frame (was: none for another 2 s).
- Different `-g` on the outputs: the last one counts for all, as before, now settled before the first encoder opens.
- **T-720** The start warning that a later output's caption options are ignored comes only when they differ from the first output's.

## 2.4.1-pre2 — 2.4.1-pre1 that builds on Linux

2.4.1-pre1 did not compile with glibc: `ptvencoder_layout.c` used `O_NOFOLLOW` and `O_CLOEXEC`, which glibc hides at FFmpeg's POSIX
level. It defines `_GNU_SOURCE` now. No other change.

## 2.4.1-pre1 — a start needs neither ffprobe nor the source (T-506, T-554)

**Bars and silence from the first second (T-506).** `-standby WxH@rate`: a start without the source puts bars and silence on every
output at once; the source joins the running outputs, lip sync as at a live start.

**The encoder remembers what each input carries (T-554).** `-layout_dir <dir>`: one small file per input address, saved after 60 s of
a steady source, refreshed daily, gone after 90 days. A start without the source, a mosaic with any of its cells missing too, builds
its outputs from it: sizes, rate, every sound, copied sounds, subtitles and SCTE-35, on the PIDs they had. A sound or copy finds its
stream by language and role, not by its place in the PMT. Outputs that turn out wrong are corrected by one restart (exit 5), 60 s
after the source is steady; a mosaic waits up to 3 min for its other late cells. `layout=` in the status line, `[PTV-LAYOUT]`.

**Choices the launcher's probe made**: a mosaic without `-r` runs at 25 or 29.97, whichever most of its cells have, and `-r max:<rate>`
caps that; `-map K:s:main` = one subtitle per cell by language; `-cc_auto` = a caption track only where the source has captions and no
subtitles; `-ladder` widths may be `auto` and the rungs above the source's height go with `-max_res auto`.

**Declared outputs against the source (T-559).** With `-audio_langs`: `decl=degraded` also when the output has a caption track and the
source sent no caption data for 10 min; the languages the source carries that nobody declared are named once. An alarm only, never a
restart.

**The same loudness on every channel (T-715, patch 0008).** loudlive measures the last 20 minutes of audible sound, not the whole
run: after weeks on air its gain hardly moved any more, and a programme much quieter than the average stayed quiet. Loud passages
count only a little, so a long ad break does not pull the programme down much; ads that go on come down to the target, a long quiet
programme comes up. A quiet passage does not bring its noise up. No change to the command line; new options `memory`, `floor`,
`slew`, `max_gain`, `loud`, `over`, `under`.

**Also**: a mosaic cell may come back with subtitles or data missing or added at the end (was: retried until all were back); a cell's
sound that comes after its picture is taken (was: silent for the run); a source that comes back tagged `und` instead of untagged is the
same source (was: exit 4); AC-3 and other copies lose nothing at the join of a start on bars (T-703).

## 2.4.0 — release (= 2.4.0-pre5)

The first stable release of the 2.4 line. Same running code as 2.4.0-pre5: only the version and these notes change.
Against 2.3.0 (details in the 2.4.0-pre1 .. pre5 sections):
- **the audio frame sync is the default** (T-643): sound is placed on the house clock by its own label, one fixed delay for
  picture and sound; what comes too late is dropped, a hole is silent. `PTV_AFS=0` brings the classic path of 2.3 back
- it ends the sound that drifts seconds late on a source whose sound labels step back and return in parts (T-712): the
  classic path's sync check took the return for a placement error and moved the sound by it, every time, with `lipsync=` at 0.
  2.2.x and 2.3.0 have it; so does `PTV_AFS=0`
- the sound follows an ad clip that comes on other PIDs and is back with the picture (T-691)
- a lasting step of the sound's labels is answered on real sources (T-686), a short repeat is no relabel (T-655)
- a track that is silent because all its sound comes too late says so (T-685); mosaic slots with late or silent sound (T-683)
- `lipsync=` is right after a step and on slow sources (T-681, T-674, T-690)
Known: a mosaic slot can stay on bars after an outage when a read timeout falls into the reopen that succeeds (T-708, in 2.3.0
too; fixed in 2.4.1); `lipsync=` can read `--` for hours after a step of the sound's labels that was not answered, with the
sound in sync (T-668).

## 2.4.0-pre5 — 2.4.0-pre4 + the sound follows an ad clip on other PIDs and is back with the picture (T-691)

**T-691: no sound during an ad clip that comes on other PIDs, and up to ~12 s after a short one** (Western Bound, 5-10 breaks an
hour, in every version since 2.2.4; single input and mosaic, both audio paths). A 2-minute clip was silent for its whole length:
128.9 s measured on air, 4.9 s with this version. Two faults:

- The picture moved to the clip's PID, the sound did not, when the clip's PMT lists its sound ahead of its video: once the video
  was taken over, that sound was no longer looked at. A sound that starts together with the video's move now takes the place of
  the one that stopped with it, at every break.
- A clip whose sound was not followed (none, or another codec): the pictures' clock steps twice, the sound's once. That one step
  was taken for the first of the two, and the sound was awaited 5 s for a second, muted, and then late. A sound that is already
  on the pictures' new clock when they step to it now joins them at once.

A track remembers every PID that fed it: the programme's sound is back with its first packet, also when it had moved to another PID
before the break or comes back on one never seen (~2-3 s then). The take-over of a sound that moves alone is unchanged.

The picture itself still needs ~3 s to follow a PID move; the sound is silent for that long, as before.

## 2.4.0-pre4 — 2.4.0-pre3 + the audio frame sync on by default, `lipsync=` right on slow sources (T-674, T-690), a short repeat is no relabel (T-655), one cushion shrink at most after a wrong one (T-682)

**The audio frame sync (T-643) is the default.** `PTV_AFS=0` brings the classic path back; it stays available.

**T-655: 170-250 ms of sound sent twice was taken for a relabel** when the source kept the delay afterwards: "repaired", and the
sound late by that much for good, with `lipsync=` at 0. The check compared the loudness every 10 ms, 17 values for 170 ms. It now
compares the sound itself too. On 3110 places in real programmes repeats are found in 97-99 % (67-94 % before), a relabel is
taken for a repeat in 0-0.3 % (0.6-4.6 %). A pure steady tone still gives no evidence. Audio frame sync only.

**T-674, T-690: `lipsync=` showed an error the output did not have while the program delay changed** (a source slower than real
time, a picture queue that ran dry): up to +680 ms with the output at 0 ms. The picture takes such a step before the sound of the
same content does; the reading now compares both at the same content. Single input, audio frame sync only; log only.

**T-682: the frame cushion shrank after 6 quiet hours, ran dry within the hour and grew again, every 6 h** (Pursuit_UP, Mysteria:
20-60 repeated pictures a round). A shrink that proves wrong within 1 h is the last one until a restart. Both audio paths.

## 2.4.0-pre3 — 2.4.0-pre2 + a lasting step of the sound's labels answered on real sources (T-686), a silent track says so (T-685)

T-686 and T-685 change only `PTV_AFS=1`; T-687 changes mosaics on both audio paths.

**T-686: a lasting step back of the sound's labels alone was often never repaired** (the known limit of pre2: sound off by the
step, or silent). Whether such a step is a relabel or sound sent twice was read from the sound's label against the latest
picture's. Broadcast muxes send big pictures slowly, so that reading wanders by 100-300 ms and gave no answer; against its
own arrival the sound's label is steady to a few ms. Now the arrival answers where only it is steady, and only when the
pictures agree. Such a step is repaired about 7 s after it. While the question is open (10 s at most) the sound's lateness
adds no delay to the output.

**T-685: a track that is silent because all its sound comes too late says so:** one line `[PTV-AFS] aK(inN) SILENT ON AIR` when
over 80 % of a minute's sound was dropped as late and under 10 % was played, one when sound is played again. The 10 s "came
after its place" line comes every 10 min meanwhile.

**T-687: a DVB subtitle or its clear in a mosaic went out one source picture early** when the slot had skipped its own picture
(a source faster than the mosaic, 25p in 29.97: -40 ms). It now goes out with the first picture shown after it.
Also on a single input: a copied packet with the same time stamp as the one before it (within 1 ms) goes out one tick later; it was
dropped as late before.

**T-681, T-689: `lipsync=` showed an error the output did not have** (both audio paths). T-681, single input: after a gap on a
damaged source the average could re-start on a picture held on screen: up to +433 ms, fading over 80 s; it re-starts on a freshly
shown picture now, as in a mosaic. Without `PTV_AFS=1` the slow corrector and the step after an audio format change read the same
average, so they no longer act on that false error either. T-689, mosaic (log only): a slot faster or slower than the mosaic
steps by one picture now and then; the line printed between the picture's step and the sound's read -33 ms.

## 2.4.0-pre2 — 2.4.0-pre1 + a mosaic slot with late sound is not silent any more (T-683)

Changes only `PTV_AFS=1`.

**T-683: a mosaic slot whose sound comes more than 150 ms behind its pictures was silent for good** (first hour of pre1 on
the sandbox: three mosaic tracks). The mosaic kept the label of the picture on air relative to the slot's start, the sound's
label is absolute: the sound always looked early, and the wait for late sound (T-670) stopped at 150 ms. Now the same
label: such a slot loses about 1 s while its lateness is learned, then plays, in sync.
- what is not the sound's own lateness is no reason to wait: a slot that comes back late with pictures and sound together
  (it re-locks within 1 s), and sound labels that go back over what came already (the sound's labels alone, single input
  too: a step back of 1.8 s for one second had the output wait 1.4 s longer for good)

**Known limit (`PTV_AFS=1`, T-686):** a lasting step back of the sound's labels alone can stay unanswered: the sound is off by
the step, `lipsync=` shows `--`.

## 2.4.0-pre1 — 2.3.0 + the audio frame sync (T-643, `PTV_AFS=1`, off by default)

**T-643: one rule for the sound: every frame is played at its place, whatever the input did.** The classic path keeps
the sound continuous with fills, trims and a corrector, each with its own cases. With `PTV_AFS=1` the audio thread only
decodes into a ring; a reader per track runs on the house clock and builds one audio frame per tick from what belongs
there: `label + program delay` on a single input, `label + the slot's lag` on a mosaic.
- missing sound is silence for exactly as long as it is missing; the track never stops
- a phase loop (at most 1 %, 30 s) keeps a run on its place, a larger error is one faded step; the fills at the door and
  the corrector are off, the post-event sync check only observes
- a track without an audio filter graph at the output rate stays on the classic path (in a mosaic with its whole slot),
  said once at start: `[PTV-AFS] ... cannot use the audio frame sync`
- a failure of a track (no memory, a filter) while running ends the process with code 4, so that the supervisor restarts it (T-657)

**Steps of the audio labels alone (T-656, T-658, T-659, T-662, T-663, T-667).** A step back of only the sound's labels is
either a relabel or sound sent twice, and the labels do not tell which. It is first played as sent; it is repaired once,
and only on lasting evidence against the pictures. Without that evidence the labels stay as they are and `lipsync=`
shows `--`. A return of the labels takes the repair back.

**T-670: sound that a source sends late against its pictures is not lost.** When it keeps coming after its place was
read, the reader reads that much later (at most 3 s; sound later than that is dropped). Only sound whose own picture was
already shown when it came counts: sound late together with its picture (a stall, a source slower than real time) is the
program delay's. In a mosaic the slot's delay does not move for pictures a little late, so there sound up to 150 ms late
counts either way. Labels and lip sync do not change; the output waits for it, so the output delay of such a source grows. It stays so until the
channel is restarted: giving it back on air would be another disturbance.

**T-511: label jitter below 3/4 of a frame (at most 20 ms) no longer cuts the sound** (WildTV, a join every few
seconds); the phase loop centres it.

**With and without the switch:** `house_skew` and `house_lag_true` are atomic (T-652); in a program with several audio
tracks each one marks itself past an erased span, the first no longer ends it for the others (T-661); an audio thread that
cannot be created no longer blocks the demuxer.

**Known limits (`PTV_AFS=1`):** each time a source's lateness is learned a short piece of sound is lost, mostly well
under 1 s; a bursty input can leave +-25 ms for single flashes (T-651).

## 2.3.0-pre15 — 2.3.0-pre14 + sound that comes late next to its pictures is played, not silenced (T-672, T-673)

**T-672: silent with live pictures on a slow source.** The silence fill of a hold ran 200 ms behind the picture on air. On
a source below real time whose sound is sent ~1.2 s behind its pictures, that is past sound still to come: every real frame
then landed behind the fill and was dropped, and the fill never ended (glo-8 ForwardOps_TV 2026-12-23: 20 minutes silent).
- the track measures how late its sound comes next to the pictures, and the fill stays that far behind (at most 4 s,
  inside the 6 s an early picture may be held)
- the silence a returning sound is padded with goes no further than the same limit
Keys vt-t672 short / long / stall / flap. pre14: short + stall silent to the end; 2.2.7: the sound up to 480 ms late there.

**T-673: silent for good on a source whose sound pauses and then comes in one piece.** After 9-15 s without sound the
backlog arrives at once, a part of it missing. The step in its labels over the missing part was read as a clock change:
MUTED, then the offset adopted, again at every hole (glo-8 Fe_TV: half the sound was on time, the output silent).
- a delay only makes sound look further behind. The timeline keeps where a stream's sound lies when it is on time; a
  forward step that ends no further ahead than that is late sound with a part lost: labels as sent, never MUTED
  (`[PTV-TL] ... late sound`, `... not ahead of the pictures (late sound, a part of it lost), labels as sent`)
- an offset adopted from late sound is dropped once the sound is on time by its own labels for 2 s (`audio on time by its
  own labels, labels as sent`)
Keys vt-t673 fetv (the real source; pre14 142 s of 190 silent, pre15 its own longest gap, 14 s), steps / back / dip (label
steps on top), vt-t672 clock (a real clock change of late sound is still repaired).
Known: a real change of the sound's clock within 30 s of a pause, on a source whose sound is always seconds behind its
pictures, cannot be told from lost sound and goes out as sent. Sound more than 4 s late is not waited for during a fill.
The `lipsync=` reading of the status line is wrong on a source below real time (T-674); the output is in sync.

**T-678: closed captions lost rows, or all of their text, when built on FFmpeg newer than 2026-12-16** (2.3.0-pre10 to
pre14 as built from upstream master; 2.2.7 as built on 2026-12-09 is not affected). FFmpeg reworked its EIA-608 decoder:
- every row of a caption is now an event of its own, and the page showed only the last one: a caption of two rows lost
  its first. The rows are put together again before anything reads them.
- a picture without caption data now counts as lost data: 45 of them blank the captions, and only 15 good ones in a row
  bring them back. At 59.94 fps every other picture has none, so the captions never came back. Only pairs that carry data
  are given to the decoder.
Key vt-t678 (kit t678key.sh): 367 finished rows of four sources, all as before the rework.

## 2.3.0-pre14 — 2.3.0-pre13 + sound never enters further ahead of the house than a picture may (T-664)

**T-664: no sound for up to 46 minutes after a source returned on a clock far ahead.** When the returning sound came
before the new pictures, its frames were placed with the old program delay D, thousands of seconds in the future;
aresample=async filled the gap with silence until its buffer was full (2796 s) and the track stayed silent long after the
source was back (cow-1 FaithNFreedom_TV on pre13, 2026-12-21; glo-1 Nilo_Filmes on 2.2.x, 46 min). Three ways in: a frame
kept in a hold carried the D of its read (T-637, pre13), a frame labelled a few ms before the first new picture found the
older D, or the source first sent its old picture buffer while its sound was on the new clock.
- one rule at the sound's door: a frame further ahead of the house than the clock lets a picture run takes the newest D if
  that puts it within the bound; if no D does (beyond the bound + the 60 s lead the delivery gate can hold), it is not
  played and the silence fill goes on: `[PTV-ADISC] ... sound labelled far ahead of the house (N s)`, at most once a minute
- the cushion target is atomic: the demux and audio threads read it
Keys vt-t664n (no pictures for 40 s after the sound; pre13 FAIL, 2.2.7 PASS) and vt-t664o (old pictures first; pre13 and
2.2.7 FAIL): PASS, lip sync 0 ms.

**T-665: no sound for 2-3 s on a source that keeps dropping out.** aresample=async pads a long forward step into its own
buffer and gives the silence out only as more frames come in. One frame placed 4.6 s ahead just before the program's delay
stepped back, the next ones dropped behind the door, and 3.5 s of silence stayed in the buffer. A step of 0.5 to 60 s is
now filled with silent frames at the door (`[PTV-ACOMP] ... filled with silence`); shorter and longer ones as before.

## 2.3.0-pre13 — 2.3.0-pre12 + sound kept in a hold keeps the D of its read (T-637) + no audio wire gap after a reopen with an unidentified audio (T-640 part 1)

**T-637: sound kept in a hold keeps its D.** The ring (T-586) feeds the sound read during a hold when the source
returns. The door looked D up by label at that moment, so a map change made in the hold (the video's resync) moved
those frames too: +1.9 s, silence before them (a short stall, vt-t636o in the pre12 gate). Each kept frame now carries
the D snapshot of its read; the format-switch replay carries it per frame and synthesized silence never inherits it.
Key vt-t637: pre12 FAIL, pre13 PASS.

**T-640 part 1: no dark audio PID after a reopen with an unidentified audio.** After a reopen whose audio the probe
could not identify, the hold fill stopped with the fresh picture and the track's own silence fill was stamped from the
last pre-loss label, behind the door, and trimmed whole: the audio PID went dark for 12-15 s (TV+M).
- the hold fill closes only once a real frame has passed the door (also the video-only-hold close); a close decided
  before the format converter is carried through it and taken once, by the real frame only
- the track's silence fill hands over to an open hold fill (door-stamped, follows the picture on air)
- the demux keeps sending sentinels to a track whose hold is open
- the sync check does not read an open hold fill
Keys vt-t640 a25 / af: pre12 FAIL, pre13 PASS. The TV+M desync itself (part 2) is left to T-643 (2.4.0); untested
edges are T-642.

**Not in pre13: T-511** (a small back step of the audio label carried instead of trimmed). Built for pre13, it failed
the full gate: on an HLS segment join the source re-stamps sound and pictures together (-8 / -8 / +15 ms every 6 s);
the pictures follow their labels, the carry kept the sound on its old place, lip sync up to 72 ms off
(prod-t512/hlsjoin, hlsjoin_drop). Reverted (owner 2026-12-21); it returns with T-643 in 2.4.0. WildTV keeps the
2.3.0-pre12 behaviour (an 8 ms trim at each join, lip sync correct; key vt-t511/wildtv KNOWN FAIL).

## 2.3.0-pre12 — 2.3.0-pre11 + the regulator paces a source whose PCR wanders against its pictures by the pictures' clock (T-630) + a big video step closes on the evidence rule (T-636)

**T-630: three clocks, the odd one out is the faulty one.** Some sources' PCR keeps time against the arrivals (so T-441's
no-clock rules pass it) but wanders against their own video DTS (glo-8 ForwardOps: PCR vs arrival 2.1 s, the pictures vs
arrival 0.35 s; NATiV: 4.5 s vs 1.6 s). Paced by that PCR, the regulator's hold re-imposed the wander on the pictures:
`[PTV-TL]` slips ("the picture came late") and repeated pictures (ForwardOps 30 min replay on pre11: 11-29 slips, 16-39
repeats; NATiV: 16 slips, 37 repeats). The same bytes with the PCR rebuilt from the pictures: 0 and 0.
- Whether the clocks wander is measured in the stream itself: at each picture's DTS, its DTS - PCR against a PCR
  received in the last 0.2 s (no arrival time in it). Which clock wanders: per 2 s bin the earliest PCR - arrival and
  the earliest video DTS - arrival (the first video PID; its PTS when a PES has no DTS). Spreads are the 5th-95th
  percentile over the last 2 min of bins (at least one bin trimmed at each end; from 30 s on). The PCR is the odd one
  when the DTS - PCR spread is above 1.2 s AND the PCR - arrival spread is larger than the DTS - arrival spread, 5 bin
  closes in a row (10 s). A relabel is taken out of the measure: the DTS running more than 1 s ahead of the PCR between
  two measured pictures while the PCR ran under 0.5 s adds to an offset the later pictures are measured without.
  WARNING `[PTV-REG] inK its PCR wanders against its pictures (PCR vs arrival X s, pictures vs arrival Y s over N s) —
  paced by the pictures' clock`.
- From then on the schedule takes, in place of each PCR, the pictures' own timestamps (the latest video DTS), as an
  ingest that rebuilds the PCR from the pictures would: an arrival stall is held through by the hold, a hole or a jump is
  classified as with the PCR; a repeated timestamp is a step of 0 (a hole's or a reopen's evidence waits for the first
  timestamp seen after it). The switch is taken as a PCR jump (the schedule continues). What is already held is
  re-timed by the new clock (each datagram by the video DTS it arrived with, no datagram later than before, none
  before now), and the hold drops by how far the pictures sit behind their earliest place against the PCR now (the
  window's 95th percentile; `held A -> B s` on the line; that much held content leaves at once — earlier content,
  absorbed by the output queues; charged only when the hold actually dropped): without it the 8 s already held still carried the wander (4 min replay: 3 slips right after the
  switch). The servo's window restarts; the PCR's rate measure is withdrawn and T-471 measures the arrivals against the
  pictures' timestamps with its own quality check.
- Back on the PCR after 10 min measured (fresh bins only) with the DTS - PCR spread below 0.75 s, or with the PCR
  keeping time against the arrivals as well as the pictures did: `[PTV-REG] inK its PCR has followed its pictures (or
  kept time as well as they did) for 10 min — paced by the PCR again`; at once after 5 s of flowing input without an advancing video
  timestamp: `[PTV-REG] inK no video timestamps for 5 s — paced by the PCR again`, or when the video moves to another
  PID: `[PTV-REG] inK its video moved to another PID — paced by the PCR again`, or when the input reopens (a new
  epoch): `[PTV-REG] inK its input reopened — paced by the PCR again` (the schedule continues).
- Every PCR still steps the schedule in content mode (the PCR's cadence rules T-441 / T-444, the PID move, the servo
  stay on the real PCR); a step's hole / jump evidence is the content's own (the arrival gap and the longest stop
  between the arrivals of the two timestamps). A step of more than 1 s whose timestamps advanced as far as the arrivals
  did is real time — a hole, a video-only gap or both in part: the schedule advances by it (no hold lost); a transport
  stop of 1 s or more inside it is a hole on the release timeline (T-589), logged as 'hole' when it is the whole step.
  Any other step of more than 1 s is a jump: `[PTV-REG] inK pictures' timestamps jump ±X s — schedule continued`.
- When the pictures stop but the input flows on (a video-only gap, the sound and the PCR still arriving), after 1 s
  (longer than an I-frame takes) the schedule runs on with the input's flowing time since the last timestamp (these
  pictures follow their arrivals; the PCR, the odd clock, moves up to 1.4 s within 2 s on ForwardOps / NATiV), up to
  the 5 s exit; what arrived in that first second is spread by the input's flowing time at its arrival: no burst, no
  silence, no hold lost (with a hold under 1 s — the default D of 0.5 s — part of that second has already left). A
  transport stop in the gap is not flowing time: the next timestamp classifies it (a hole on the release timeline, or
  a stall the hold absorbs); at an exit before one, the PCR's own step across the stop does (the hole rule on that
  step; only holes after the arrival of the last timestamp fed). A timestamp that comes back behind the continuation by more than 0.1 s is late pictures: the schedule
  continues and their net catch-up (content minus arrivals, beyond its best so far, for 60 s) does not pay that time
  again — arrival jitter nets out; a whole step back of
  more than 0.1 s is a jump; one a little behind is taken back by 0.1 s at most. The exits re-base on the previous real PCR: that step is the
  PCR's own (a hole at the exit stays a hole).
  Replays: 1 s, 3 s, 7 s gaps, 3 s gaps every 30 s, 7 s gaps every 40 s, 3 s holes inside 5 s and 10 s gaps, a 0.7 s
  stop inside a 3 s gap: hold 6.4-8.5 s of 8 at the end, no timeline resync.
- A switch in or out waits while a transport stop of 1 s or more is not yet classified by the clock in use (the PCR's
  step, or the pictures' next timestamp); only new advancing timestamps feed the measure. The hold is cut once per
  measure: no second cut within 2 min of one (counted from the cut itself). The late-picture counters restart at a
  switch.
- A source whose pictures are the odd one (a DTS step, video DTS swinging against a good PCR: Reelz, Mysteria) stays on
  its PCR. A real PCR jump, a video PID change or a reopen restarts the measure. Replays (recorded arrivals, -regulate 8):
  ForwardOps 30 min / 4 min and NATiV 30 min as listed above went to 0 slips after the switch (NATiV: 2 slips at 34 s,
  before the rule can judge); Reelz and the rebuilt-PCR controls never switch. T-441 decides first: an input it
  passes unregulated is not switched. `PTV_DIAG`: `[PTV-REGDIAG] … clock content`. `PTV_NO_REG_CONTENTCLOCK=1` = never
  switched (2.3.0-pre11).

**T-636: a big step the video opens on running pictures closes on the 1 s evidence rule.** A +3 s video relabel on Reelz
(audio sent ~1.8 s behind its pictures) waited the T-451 big-step window's full 3 s cap: the pictures were held 2.82 s
(video_q empty 3.0 s, frame_q 2.3 s) and 68-69 pictures repeated. Now a big step (> 2 s) that the video opens, on
running pictures, closes as soon as it has 1 s of evidence when the window's own closing test — the classification it
would make at its end (a probe; the state is restored when it does not close), the audio count, and the T-463 rule
that the video decides a big step alone — says the video decides alone. Never after an outage, never on a partner
crossing of a single packet. Reelz +3 s relabel: 68 -> 7 repeats, the same decisions, in sync. Accepted: a video-only
excursion of more than 2 s that returns within 1-3 s now commits after 1 s, as every smaller step already did.

**Known, not in pre12:** T-637 (after a stall declared shortly before the source returns, the hold's silence fill can
cover up to ~1.6 s of late real audio over moving pictures; load-dependent, seen once in 15 runs), T-635 (detector
residuals), T-634, T-638 (two gate rows' media not frozen).

## 2.3.0-pre11 — 2.3.0-pre10 + a reopen that finds the streams in another order (T-620) + declared-audio fixes

**T-620: a reopen finds the source's streams by PID.** Single input. A stream born after the open (a PMT update: a new
audio, a declared language that appeared later) sits at the END of lavf's stream list; the fresh probe of a reopen orders
the streams by the PMT. When the new PID sorted before an existing data PID (SCTE-35), the index-by-index check read the
same source as RESHAPED: exit 4, the wrapper's re-probe, 25-40 s dark. Now:
- The layout at open is matched by PID first (the same type, language, video codec and time base; an audio taken over
  by T-484 on the PID it really rides, then on its own), then what is left by type in order (a renumber, as before).
- The same layout at the same indices (also renumbered in place, a missing tail, streams added at the end) is judged
  exactly as before.
- Otherwise only the streams the output reads count: each found with its language (a declared track's audio: assigned
  again by language), video codec and time base, an audio on another PID without gaining a role (description, commentary, impaired: English
  main never continues as English audio description; a role lost is tolerated — a probed AC-3 takes its role from
  bsmod, a stream born mid-run from the PMT descriptor), a copied stream with its codec; a declared copy or declared audio not
  found waits for its source; another one missing = incomplete (10 s retry, then RESHAPED; at once when an unexplained
  new stream is there); a renumber together with new streams stays RESHAPED.
- Accepted: every per-stream state moves with its stream (label ledgers, AAC labels, the video / audio / copy bindings
  and their queued packets, the program timeline) — lip sync after the return as after any outage. A new audio stream
  inside the kept range joins the program clock and stays a T-484 take-over candidate (also across later reopens); its
  timeline starts fresh (nothing of the stream that had its index). An audio taken over (T-484) is matched on each of its
  two PIDs with that PID's own language (the original returning restores it).
- Log: `[PTV-SRC] in0 came back with its streams in another order (N mapped streams on a new index[, renumbered][,
  declared tracks waiting for their source]) — matched by PID, resumed in-process` (nothing moved, an audio take-over
  kept: `came back matched by PID (the mapped streams at their indices…) — resumed in-process`; "waiting" = declared copies);
  a declared audio track is assigned again by language and its outcome logged once, after the assignment
  (`[PTV-DECL] … after the reopen: pid 0x…` or `… not in the source after the reopen — silent on its PID until it
  appears`); a copied stream back with another codec: `[PTV-SRC] in0 copied pid 0xA came back as pid 0xB <codec> (was
  <codec>)`, then RESHAPED.
- `PTV_NO_REOPEN_PIDMATCH=1` = the index check only (as pre10).
- T-484 take-over (also for a late-born stream): the new PID may not carry a role the silent one lacks; a silent
  track with exactly its role is preferred.
- Also on the unchanged layout: a copied stream that came back with another codec is RESHAPED (was: carried on, its
  packets on an output set up for the old codec), and so is a mapped audio renumbered onto a PID with a role it lacked
  (description, commentary). An audio on its own PID is never judged on its role (a probe derives AC-3 roles from
  bsmod only when it decoded audio).

**T-624: `[PTV-RATE]` WARNING when the source rate is no standard rate.** Without `-r` the house rate is the source's
lavf average frame rate; on an irregular source it can be off (AlrightTV: 25p with an extra picture 20 ms after a regular
one every ~2 s read 29 fps since 2026-12-13 — the output ran at 29.3 fps). The start now warns: `the source rate X fps is
no standard rate (r_frame_rate N/D): the start-up estimate may be off on an irregular source — set the channel's rate
(-r <rate>, SV_FPS)`. Behaviour unchanged; the channel's fix is its configured rate.

**Declared audio fixes (T-621, T-626).**
- `decl=` refusal: only a map ptv_bind_parse reads as a rule is refused — an audio metadata selector such as
  `-map 0:a:m:title:main,decl=1` is no longer mistaken for one.
- While the followed program is re-acquired (its PMT gone, e.g. a service-ID change, up to 4 s) no declared track takes a
  new stream or moves to another one; a fill that stops being one is still released.
- A fill whose own PID gets the declared language is promoted before anything else is decided (one pass, no detour).
- Membership: a declared track takes only a stream of the program it follows — the PMT list once seen, before that the
  open's first program listing the video (also at start: T-626, a PID in no PMT filled a declared track for up to 1 s).
- SCTE-35 adoption (a declared SCTE-35 PID taking its stream) is published under the copy lock.
- Note (membership at start): a source listing one video PID in two programs (prog 1 = video + eng, prog 2 = the same
  video + spa) binds declared tracks only from the first program listing the video — at start and after a reopen as
  already at run time (pre10 bound spa at start from the other program and lost it at the first PMT check).

## 2.3.0-pre10 — 2.3.0-pre9 + the declared audio layout (T-543, T-559 audio part)

**New: `-audio_langs xxx[,yyy…]` (wrapper `SV_AUDIO_LANGS`).** Single input, transcoded audio. The output's audio is the
channel's declaration: one stereo AAC track per declared language, in that order, on the language's v2 PID (por 1347,
eng 1122, …; `deu` = `ger` 1149), tagged with the declared language, from the first second, whatever the source carries.
The PMT never changes with the source.
- Each track takes its own language (the audio-rule ranking, `-audio_lang_override` applied, never audio description
  or commentary, one source stream per track). Without it: an unclaimed `und` stream (DEGRADED), or, only while no
  declared language is in the source at all, the first other labelled stream (MISMATCH), else silence on its PID
  (the T-386 placeholder, silent from the first picture and through holds).
- Its own language takes the track over in-process when it appears (a PMT update, a new PID; an orphaned track's
  language on a new PID); a fallback is handed over, or promoted when its own PID gets the language. No restart.
- A fill is let go when it stops being one: its PID gets another declared language (it moves to that track when that
  track has no source of its own; never two tracks on one stream), or a declared language appears while it fills from
  another language. A bound stream flagged audio description / commentary or moved to a codec with no decoder by a
  PMT update is let go too. A let-go track takes an unclaimed `und` stream, else is silent until its language appears.
  A T-427 re-bind of a declared track never takes a stream another track feeds. A track without a source takes an
  `und` stream that starts flowing (also one born after the start). No T-484 PID take-over on a declared channel: a
  moved language is adopted on its new PID instead.
- After an in-process reopen the tracks are assigned again by the same rule, on every audio stream of the new open
  (also one added after the old streams): an audio-set change is not RESHAPED; a language that left goes silent
  (hold-fill silence on the house clock), one that moved PID follows.
- Status token ` decl=ok|degraded|mismatch`; `[PTV-DECL]` lines at start, at every change and once a minute while not
  ok (alarm only, never a restart). A pick without a decoder stays a silent declared track.
- `decl=` in a hand-written `-map` is refused (it is `-audio_langs`'s own), and so is any other map of audio beside
  `-audio_langs` (`-map 0:1`, `-map 0`).
- Channels without `-audio_langs` run as before.

**Fixes.**
- **T-618:** an audio rule longer than 31 characters was cut when copied into the audio state, so a re-bind (T-427) or
  a deferred mosaic slot's bind parsed a broken rule. Every `SV_AUDIO_RULES` mosaic map (`K:a:main,label=…,title=View
  N,default=1`) was affected; no channel sets `SV_AUDIO_RULES` today. Now 128 characters; T-427 re-binding now acts on
  such rules (as designed).
- **T-427 re-bind:** with no stream in the track's language + role present at all, the selector was asked with an empty
  set, which it reads as "every stream" — a gone stream could be kept or picked; now the track goes silent ("pid … gone
  and no other … track"), as designed.
- **A reopen accepted with fewer streams** (a declared SCTE-35 or declared-audio source missing at the tail) shrinks the
  program timeline to the new layout; it walked the old stream count over the shorter context. A reopen validated only the
  first 64 streams of the open layout; now every one. A declared SCTE-35 that appeared inside a stream range adopted
  together with a later audio stream lost its cues for good; now taken with it. The PMT membership list holds 128 PIDs
  (was 32).

Keys: t543key cases late, undfill, handover, reopen, reopenfra, oneund, ad, adlate, twolate, alias, phold, relabel,
dstpop, fraspa, adgain, reopenund, undlate (these judge which output track carries sound); t543parse. Known limit
T-620 (pre-existing): a reopen whose fresh probe orders the streams differently from a stream adopted after the start
can still read as RESHAPED (exit 4).

## 2.3.0-pre9 — 2.3.0-pre8 + review fixes for T-603 and T-608

**Fixes only.**
- **T-603: two audio tracks relabelled together are repaired together.** On a channel with two audio tracks, both
  stepping back by the same few hundred ms on running pictures, the second track (fewer PES, its first frames arriving
  after the first track's) could close the event before a picture arrived after it and went out as sent, |step| out of
  lip sync against the first, repaired track. A track whose new run began with the first one's, or that has the same
  step (within 150 ms) while the pictures still run, now shares its evidence. A track that restarts on its own later
  (the pictures paused for more than 0.3 s first), or next to a first track that came back, still needs pictures of its
  own. Key t603akey (two AAC tracks
  −303 ms).
- **An HE-AAC stream keeps its re-timing across one damaged packet** (follow-up of T-608 in pre8). A packet without
  an ADTS header on an AAC stream read from its own PID reset the stream's learnt ADTS rate, so for the next 3 frames
  the labels of HE-AAC frames inside a PES went back to lavf's (T-348). Now the rate is kept; on an audio taken over
  onto a new PID the next ADTS frame still starts afresh, as in pre8.

## 2.3.0-pre8 — 2.3.0-pre7 + T-608 and T-603 (sandbox soak + kit keys)

**Fixes only.**
- **T-608: a source that moves its audio to a new PID during an ad break keeps its lip sync.** On cow-1
  Nothing_But_Sportz (Amagi break cycle: video + audio to PIDs 0x1e1/0x1e2 with clock jumps, and back) the audio taken
  over onto the new, never-probed PID had only the first AAC frame of each PES labelled; the timeline read every PES as
  an outlier, pictures after the jump went out on the old program offset and the delay re-locked about 120 s off (status
  line lipsync -116 s for ~100 s, 47 episodes in a day). On an audio taken over from another PID, a frame inside a PES
  without its own label now gets the previous label + its ADTS frame duration once two headers agree on the rate (what
  lavf does on a probed stream); those derived labels teach the clock-wrap logic nothing.
  New log line: `[PTV-DEMUX] input '…': stream #N now from pid 0x… (never probed) — labels of its frames inside a PES
  derived from their ADTS headers`. Key t608key.sh.
- **T-603: a source restart no longer shifts the sound by its small clock step for good.** When the audio came back
  after an outage a few hundred ms "behind" its old end (its own new clock) and the pictures followed later on the same
  new timeline, the step was repaired as a relabel and lip sync stayed +243 ms off (2.2.7 too). In an event the audio
  opened on an input with video, a small step back on an audio (−0.15…−2 s) is now repaired only when the pictures ran on
  past it on their old timeline (a run of pictures, not the stale tail of an outage); otherwise its labels go out as
  sent. Audio-only inputs and events the video opened keep the old rule. Genuine relabels on running pictures,
  also inside HLS-burst delivery and on two audio tracks at once, are still repaired. The event line names each stream's
  remedy: `[s1 -0.280 s, repaired +0.301 s]` or `[s1 -0.221 s, the pictures did not run on past it]`, headline
  `single-stream step back without the pictures running on past it, labels as sent`. Rare packet orders where a genuine
  relabel goes out as sent are accepted (T-614). Keys t583skey, t603key (two audios), t603hkey (HLS bursts).
- **Not in pre8:** T-597 (backlog, owner 2026-12-14).

## 2.3.0-pre7 — 2.3.0-pre6 (never published) + the fixes its gate and the reviews found (T-599, T-600, T-583, T-598, T-596)

pre6's candidate gate found 4 regressions; pre6 was not published. pre7 = pre6's content + these fixes. **Fixes only.**
- **T-599: a mosaic slot's sound is no longer dark 5 s after a source excursion.** At the second step of an excursion the
  video stepped onto an audio that had stepped first, alone (muted); the T-591 rule (pre6) took that audio's own run for a
  hiccup and awaited it, and its packets went out on the step it had already taken (−14 767 s into aresample, gate
  mv04-t451/sync_excursion). T-591 now acts only when another audio crossed; otherwise the existing step rules decide.
- **T-600: a storm of short source holes no longer darkens the audio.** Pictures from just before a hole, delivered late
  across it, passed the "every picture late" resync: the delay jumped up by the hole and back on the next picture, and the
  audio frame that took the passing delay left its PID dark 4.2 s (gate sync_storm_2; with the bank off since pre6). The
  resync now needs late content spanning at least half its window, and a picture shown ends a late run.
- **T-583: the sound is continuous after a source restart that labels its audio far ahead of its pictures.** Owner
  decision 2026-12-14: labels stay as sent (lip sync may stay off by the source's own offset there) and the sound must not
  chop. The delivery gate's FIFO (1024 entries, 21.8 s of AAC) filled on a 35 s lead; the demux then shed audio and
  aresample padded it: ~0.1 s of sound per 1.7 s. It now holds 60 s of lead (sized per audio track; `PTV_DELIVERY_MAXQ`
  still overrides). Keys t583 / t583m / t583r (continuous sound) + t583b.
- **T-598: bursty classification without the bank lasts as long as the bank would.** An isolated stall while a cadence's
  classification is still live now refreshes it as a pattern (bank decay), not as a lone stall (10 min). Unregulated
  inputs only. Key t598key.sh.
- **Log:** at start one line points to the legend (`log legend: ptvencoder -log-legend …`) instead of printing the compact
  legend; `-log-legend` is unchanged and named in `-h` (owner 2026-12-14). T-596: the `[PTV-SYNCCHK]` legend says the 5 s
  agreement applies at 25-60 ms.
- **Not in pre7 (held for pre8):** T-603 (a step back after the audio's own silence repaired as a relabel, +243 ms; 2.2.7
  too) — to be decided from the sound (T-087 content check); T-597 (a cushion GROW judged 3 s late can cut D at an event
  inside the grace; rare).
- **Kit / configs:** the bursty fixtures run with the `-regulate 12` opt-in a bursty channel needs, plus one fixture of the
  default on bursty input (rich2997long-t361u); sandbox bursty channels got `SV_REGULATE` (owner 2026-12-14).

## 2.3.0-pre6 — 2.3.0-pre5 + fixes from the pre4/pre5 sandbox soak (T-589, T-591, T-590, T-593)

**Fixes only** (no new feature).
- **T-589: a source hole no longer adds delay for good.** On glo-8 SOFAST TOLLY_TV / ACE_TV every source hole (the source
  stops 2-5 s and its clock resumes as far on) left the frame queue that much fuller, until the 160-picture cap turned the
  next small burst into a catch-up cut (`[PTV-FRAMEQ]`, `D … catch-up cut`, ACE −19.4 s in 48 h on pre4). Two causes,
  both against the frame synchronizer's one fixed delay:
  - **The auto-bank is off by default** (owner decision 2026-12-04, T-552 b: the burst buffer is a per-channel opt-in,
    `-regulate D`). It armed on the holes of a regulated input (9 s on TOLLY = 225 pictures against a 160-picture queue).
    `PTV_AUTOBANK=1` brings it back; `PTV_NO_AUTOBANK` still wins. Without the bank an input is still classified bursty
    for the clock estimator; an unregulated single input logs its stalls as `[PTV-BURSTY] … — no bank (the burst buffer
    is opt-in: -regulate D)`, a regulated one keeps the regulator's `at the input` report.
  - **A hole the regulator measured is no starvation for the adaptive cushion.** Two holes within an hour raised the
    cushion 25 -> 100 pictures (`[PTV-CUSHION]`) and the servo ran the house 0.6 % slow to fill it: +3 s for 6 h. The
    regulator now keeps the window each hole plays in (release timeline); a frame-queue starvation is judged 3 s after
    it ends and is not counted when it lies in such a window. Genuine late delivery (a stall, then a burst, nothing lost)
    still raises the cushion. Keys t589key.sh (TOLLY's own source: pre5 queue 23 -> 75, pre6 23 -> 27) +
    `T589_EXPECT=grow` (late delivery: the cushion still grows).
- **T-591: a second audio's hiccup at a clock step is not its crossing.** At a step back where the copied audio crossed
  with the video and the transcoded one only had a short run of its own (0.128 s), that run counted as its crossing; its
  old packets went out on the new offset (+12844 s into aresample, no sound until a restart; cow-2 Racer_TV). It is now
  awaited on its new path like any audio that did not cross. Key t591key.sh.
- **T-590: no lip-sync step inside a damaged source's wobble.** After a source resent its last 4 s (glo-8 RaceCentral_TV,
  `PCR jump -4.0 s`) the step-back erase takes one jump off both streams whose labels had stepped a little differently
  (3.962 / 3.989 s); the check read that difference (+27..32 ms), and it flipped sign seconds later: `STEPPED` +32 then
  −35. A step under 60 ms now needs 5 s of agreeing readings (was 2 s), with 13 s (was 10 s) before `no steady reading`
  while the reading is 25-60 ms. Key t590key.sh (RaceCentral's own source, its last 4 s resent every 90 s).
- **T-593: a lip-sync watch with no decision gives up.** With a deep frame queue (an opt-in burst buffer) no picture shown
  pairs with the sound and the watch stayed `undecided — no picture pairs with this sound` for minutes (glo-8 TOLLY_TV). A
  watch with no decision 60 s after its event now gives up (`[PTV-SYNCCHK] … gave up N s after it — …`; a new event
  starts a new watch and its own 60 s), is re-opened once when the sound pairs again on a clean source (`clean again
  after a give-up`, at most a second give-up for the same event), and is then left to the corrector. Key t593key.sh.

## 2.3.0-pre5 — 2.3.0-pre4 + one hole, one behaviour (T-579)

**Fixes only** (no new feature), from the pre4 sandbox soak and the T-578 investigation.
- **T-579: a hole the audio crosses first is one program event, like one the video crosses first.** A hole whose first
  packet after it was audio was kept on the audio alone (`hole kept — J … within its own silence`); the video then crossed
  as a `single-stream step, labels as sent`: no program event, so the delay was never decided and a deep backlog of
  pictures waited the hole out behind the house (`[PTV-FQBP]`, then `[PTV-FRAMEQ]` and catch-up cuts). The same hole
  resumed on a video packet was one event with `D a -> b s (… new content ahead of the house …)`. An audio that kept the
  hole alone within the last 3 s, by about the video's jump, now counts as the video's partner — one program event, the
  delay decided at once — and its silence counts as wall evidence of the same outage (otherwise one picture was erased
  and the sound ran 40 ms off).

## 2.3.0-pre4 — 2.3.0-pre3 + frame-sync fixes from the first 2.3 sandbox soak (T-578, T-582, T-584, T-586, T-587)

**Fixes only** (no new feature): the pre3 soak on glo-8 found two channels whose picture stalled for a long time after a
source event; a third case was found while fixing the second, two more by the pre4 gates (T-586, T-587).
- **T-578: a picture ahead after the frame queue dropped is a catch-up cut.** A bank retiring onto a full frame queue
  (the video_q bank decoding in one burst) left the 2.3 slot rule waiting for an "ahead" picture while the full queue went
  on dropping everything behind it (glo-8 ACE_TV: about 0.2 new pictures a second on air for 832 s). The drop is the
  catch-up: D is cut so that picture is the next one shown, `[PTV-TL] D a -> b s (catch-up cut: the frame queue dropped
  its oldest pictures)`; a run of cuts is counted into one line when the drops stop.
- **T-582: re-lock when the source's video time goes back.** A video step kept as sent backwards (the timeline's
  "single-stream step, labels as sent") made every new picture look like the surplus of a faster source (content already
  shown) and it was dropped until the content passed the last one shown (glo-8 AFC-ANG-ONEPA-TV+M: 2 h black after an
  85 min loss). The surplus discard is bounded to 1 s behind the content shown; further behind, the clock re-locks at
  once at its fixed delay, `[PTV-TL] D a -> b s (re-lock: the source's time went back)`.
- **T-584: a source time before the house origin keeps its own content index.** After a step back further than the
  channel had run, every picture's content index was clamped to 0: one picture shown, the rest discarded (frozen
  picture). The index is kept (negative); captions keep the old stamp; a SCTE-35 cue is dropped only when it would be
  placed before the output's start (it was: labelled before the anchor, so every cue after such a step was lost).
- **T-586: the sound of the first pictures after a source restart is kept.** Real sound arriving while the source still
  holds is not fed (the hold fill covers the track; damaged fragments must not pile up). With T-582 the picture comes back
  at once, and a source whose sound returns ahead of its picture lost the sound of its first pictures (gate key
  vt-vfgap/sync_vfirst_18: two flashes without their beep). The newest 2 s of that sound are kept and fed first when the
  source is back; what the fill already played is trimmed at the door as before. `[PTV-SRC] aK(inN) the source is back:
  the last N s of its sound from the hold (M frames) fed first`.
- **T-587: the re-lock needs a run of pictures, not one straggler.** A source whose time went back sends a run of
  pictures behind the content shown; one late picture from before a gap, decoded after the first picture after it, is
  not that (gate key vt-cap-awe/gap_20, a real AWE capture: re-locked on it, the sound was placed 21 s late and the
  output stayed silent 21 s after the return). The re-lock now waits for 1 s of pictures in a row more than 1 s behind;
  a straggler is dropped as before.

## 2.3.0-pre3 — 2.3.0-pre2 + the 2.2.6 / 2.2.7 fixes (T-562, T-567, T-570); the first 2.3 soak candidate

**No new 2.3 feature** (owner 2026-12-08: soak 2.3 first, then the features): this pre carries the fixes released on the
2.2 line since 2.3.0-pre2, so the first sandbox soak of the 2.3 input redesign (T-551) runs with them and every channel
can be compared with its same-source 2.2.7 production twin.
- **T-562 (from 2.2.6):** a regulated input follows only its PCR clock measure, never the burst-biased video estimate
  (glo Unique_TV: +19 500 ppm lock on the video estimate, then a false SELFHEAL and repeats).
- **T-567 (from 2.2.7):** after a source hole the regulator refills its hold at most 1 % slow (was 2 %, above the output
  servo's 1.5 %): no more repeat trickle and false `[PTV-SELFHEAL] frame_q starved` during a refill.
- **T-570 (from 2.2.7):** a dead source logs `in0 LOST: no video or sound` and `reopen attempt #N failed (no video
  within N s)` instead of "Immediate exit requested".

## 2.3.0-pre2 — 2.3.0-pre1 + bursty-source advice (T-552 c) + follower rungs keep rung 0's picture (T-553, T-558) + dead absorber code removed (T-454)

- **T-552 (c): the log says which `-regulate` a bursty channel needs** (owner 2026-12-04: the burst buffer is per-channel
  opt-in, a fixed delay accepted on that channel only; a default channel never keeps a grown delay). The input
  regulator counts its stalls of 1.5 s or more per minute; when the last 10 minutes hold at least 3 and the worst is
  longer than the hold (D < 1.2 x worst), it logs once a minute a WARNING
  `[PTV-BURSTY] inN bursty source: S stalls >=1.5s in the last 10 min (worst Ws), longer than the hold (D d s) — set
  -regulate Ns in the channel config (fixed delay +x s)` with N = 1.5 x the worst stall rounded to the second, capped at
  12 s. Silent when N is not above the current D, and on an input whose PCR is untrusted. The v0.9 PTV_PREROLL_MS
  advice of an unregulated single input now names `-regulate` too.
- **T-553: follower rungs get 32 more frame-queue slots than rung 0** (`PTV_RF_SLACK`, single input with rung follow;
  a mosaic is unchanged). Under the bank or a deep prime rung 0 waits for space in its queue while the followers drop
  their oldest picture at the same capacity; with rung 0 at its cap the decoder handed each follower the next picture
  before it had taken this tick's, and drop-oldest dropped the picture rung 0 was showing (cow-1 Western_Bound
  2026-12-03, after a fast PID flip-back: rungs 1-5 repeated ~450 ticks a minute for 2 min). Same fix as 2.2.5-pre2.
- **T-558: a follower takes the picture rung 0 parks out of its queue.** Rung 0 can hold its next picture out of its frame
  queue (behind a content gap / the pulldown lookahead) while its own queue keeps dropping its oldest; in a follower's
  queue that picture was the oldest, so when a queue's worth of newer pictures arrived during one park the follower dropped
  it and repeated its last picture until rung 0 moved on (`[PTV-RUNG] rung N: ... without rung 0's picture`; 30 ticks at
  3.3x over-delivery, 106 with `PTV_FRAMEQ=64`). The record rung 0 publishes per tick now names the parked serial and a
  follower pulls its copy out of its queue too, dropping the older pictures rung 0 already passed. 2.2 has the same
  follower code but its queues never filled on this key (rung 0 stays at cap − 8), so 2.2.5 does not carry it.
- **T-454: the dead per-stream absorber residue is gone** (no behaviour change). `demux_unwrap` still computed, on every
  packet, state nothing has read since 2.1 (the timeline replaced the per-stream absorber): the delivery-cadence EMA, the
  current packet's wall gap and the PES-tail carry (`wall_cad_us`, `pkt_wall_gap_us`, `tail_gap_us`, `tail_wc_us`), the
  whole-input stall time, the video-progress snapshots (`gap_vsnap`), the forward-excursion memory, the one-packet
  outlier revert (it could never run: nothing armed it) and the copy follow-up it fed. Removed with the switch
  `PTV_NO_PESTAIL` (it only switched that dead carry). The one live write there stays: a video pause > 500 ms marks
  damage for the output clock (T-327).

## 2.3.0-pre1 — one program map, frame-sync video (T-551, re-acquire redesign v2)

Opens 2.3 (owner 2026-12-03 "go with all P0 to P6"; plan = the shared Claude Doc "ptvencoder — re-acquire redesign v2:
one program map, frame-sync video"). Replaces the redesign's phases 3-4 candidates (2.2.5-pre2cand1/cand2, not released).
Single input only; the mosaic was a frame synchronizer already and is unchanged.
- **One program map D(S)** (`ptv_pmap_*`): the program delay of content label S in whole house ticks; output time =
  (S - h0) + D(S). Written only by a program decision, each logged as `[PTV-TL] D a -> b s from content X s (why)`:
  a timeline program event (new content late: D grows by its lateness, measured where the house stood when the first new
  picture ARRIVED; far ahead: the lead is given back down to the cushion), a slip (a picture 1-2 ticks late), and two
  resync guards (every picture late for max(0.5 s, 4 ticks); a picture beyond cushion + 2 s ahead). A kept hole or a hold
  does not move D. `hs=` on the status line prints D of the picture on air.
- **Frame-sync video clock:** a picture's slot = content index + D; a slot already passed = dropped (late) or surplus
  (decimated); a slot ahead = the held picture repeats until it is due. The output pts runs on by one tick (never
  recomputed after D changes). Gone: the leap / max() placement, the rejoin map (T-077), the rejoin wait (T-472),
  VO_HOLD (T-076/T-345/T-503), the film/slower-source pop branch (the detector stays).
- **Every stream reads the map at its own label:** transcoded sound at the graph door (label + D), the silence fill
  (house output + h0, only while the track is silent), copied AC-3/MP2 stamped at read time (no vwait, no resume park;
  the pre-anchor park stays). Sparse copies (subtitles, teletext, SCTE-35) and captions stay on their picture: they wait
  until the video shows their content (the T-100 record), because the frame sync moves D at the picture (a slip, a
  resync) after their read — stamped at the read they went 0.7-1.4 s early under flapping / stalls and 120 ms early at a
  both-stream step back (the first 2.3.0-pre1 gate: 8 keys).
  Gone: the record door (T-409), the post-rejoin buffer, the T-535 hold-start value. In a fill, ANY step back of the
  sound is trimmed at the door (was capped at 15 s: one stale frame 24.6 s behind passed, the fill replayed the span and
  the PID went dark 1.9 s — vt-cin50-s1/loss_500).
- **Second-gate fixes (cand4):** (1) a program event writes D at the label its new content goes out with (source label
  + k_new; it was + (k_new - k_old), right only at a run's first event: an excursion's return wrote D +14767 s for every
  label, the sound went out 4 h ahead and its PID stayed dark — vt/vt-ar01/vt-mirror sync_excursion, vt-tbsplice/loopcap_40);
  (2) "far ahead" at an event is the clock's own bound (cushion + 2 s), one rule: at + 2 ticks the normal arrival lead
  (1.02-1.3 s) moved D at most first events and pushed the sound behind the door (vt-ap-ownp/sync_vfirst_8: PID dark
  2.8 s); (3) while the source holds (not back as a burst) the hold fill owns the track — real fragments and the track's
  own silence fill are not fed (2.2's T-083/T-315 rule; std-info/sync_loss_500: PID dark 3.3-4.3 s); the silence fill is
  released when the returning sound passes the door, not when it arrives.
- **Switches removed:** PTV_TL_NO_VMDOOR, PTV_NO_VO_HOLD, PTV_NO_REJOIN_MAP, PTV_NO_RJ_PRIME, PTV_NO_AVLOCK (gone with
  their code); PTV_NO_HS_GAPKEEP, PTV_NO_VGAPFILL, PTV_NO_VGAP_SRC, PTV_NO_DECIMATE (the feature stays always on). There
  is no switch back to the old clock: the rollback is 2.2.5-pre1 / 2.2.4.
- **Keys:** the redesign's regression set (vt-t533/back, sync_storm, std/rich/rich50b sync_flapping, vt-cin50-s2/loss_500,
  vt-t537/sync_hwflip, std/sync_stop_10) and the option-A set (loss_100 family, sync_ac3_*, sync_vnull_*, sync_bursty_6,
  sync_clean) + T-547 / T-548 PASS; the one non-PASS = the KNOWN SCTE-35 lead line (rich25b/sync_flapping, as on
  2.2.5-pre1).

## 2.2.5-pre1 — a return after a loss is ONE program event (re-acquire, phase 1); the fill follows the output clock (T-542)

First step of the re-acquire redesign (owner 2026-12-02: one universal rule for source loss and return, as professional
encoders do — no case rules, no new switches; plan in the shared Claude Doc "ptvencoder — re-acquire redesign").
- **T-547 (glo-1 AFC-ANG-ONEPA-TV+M, 2026-12-02):** the source came back after a 90 s loss on a timeline +42 700 s ahead,
  the sound 12 s before the picture. The sound opened a timeline window alone, it closed without the picture ("single-stream
  step, labels as sent"), the T-535 path played it through the hold, the picture came back as a second single-stream step and
  only the picture was mapped onto the house: lipsync +27 553 065 ms, the sound dead, sync_check restart after 8 min. Now,
  while the source is held, a window a sound opened waits for the picture (no cap; the oldest held sound is dropped when the
  window is full — the hold covers it with silence) and runs its 1-3 s from the picture's arrival. One program event, one offset for every stream. Key: kit
  `sync_jump_return_80` on rich2997b with the return rebased +42 700 s and the picture 25 s after the sound (dev media k547):
  2.2.4 FAIL (45 flashes without their beep, lipsync +26 103 126 ms, the corrector disarmed, the sync check undecided for
  good) -> PASS (one program event, lip sync +1 ms after the return). The gate's 67 return keys PASS.
- **T-542 (glo-4 ENT-JHONATHAN-RA_TIM_BUM, 2026-11-30):** with the audio PID gone and the house following a source +6715 ppm
  fast, the silence fill synthesized the WALL time — 0.4 s/min too little sound; the early-video hold grew to 12 s and
  sync_check read the wire 3.9 s apart -> restart. The fill now covers the output clock's progress (single input; a mosaic slot
  keeps the wall). Key: `sync_audio_gap_600` on rich2997long, sender +6715 ppm: 2.2.4 hold 0 -> 1954 ms in 10 min and
  sync_check D -2.43 s when the sound returns -> hold flat ~730 ms, D within +0.25 s.

## 2.2.4 — release: 2.2.4-pre7 unchanged, version only

**Same code as 2.2.4-pre7** (adaptive-2.2 f1d5ceb10f), whose running code is 2.2.4-pre6's (pre7 changed only `-h` and the
legend text); only `PTVENCODER_VERSION` changes. Released by the written criteria (owner 2026-11-20: "release needs to keep
channels stable and in a/v sync"), not by sign-off. What makes it the release:
- **Soak of pre6** (2026-11-29 ~05:22 CET -> 2026-11-30 05:42 CET, 24 h incl. the US night) on the soak tier live-transcoder (8) +
  tmtg-cow-transcoder-1 (64) + tmtg-cow-transcoder-2 (29) = 101 channels, every one on its first start: 0 unexpected exits,
  0 sync_check restarts, 0 fatal, 0 rung divergence, 0 SELFHEAL, 0 unclean, 0 held-4 s; 1487 sync-check verdicts in sync,
  0 `[PTV-SYNCCHK] STEPPED`; 0 of 101 channels beyond +-25 ms at the end. Every lip-sync reading beyond +-25 ms explained, each
  a single 10 s reading with the next one back in sync, except PATRIOT-LVTV_Portugal (-31/-26 for 20 s while the source
  flapped after a 254 s loss; the 2.2.0 control read +384 -> +5 over 2 min): source events (corrupt pictures on Curiosity_* /
  Catholic_History, audio label steps on Greater_Love_TV / UPTV / The_F1rst_TV, the TruBLU PCR jump; UPTV -1399 read -865 on
  the 2.2.0 control in the same second) and 7 one-frame samples (-33 ms) on cow-2 REVn in0 (T-536 class; the 2.2.0 control
  had 501 readings beyond 25 ms there the same day).
- **T-540 live:** cow-2 MV_2x2_TruBlue in1, about 34 late-slot re-locks on 11-29, every reading within +-10 ms except two single
  readings (+45, +78) where the source audio stepped back 43 ms in the same second; the 2.2.0 control on cor-2 read up to
  +-108 ms for 20-40 s at the same moments.
- **pre6 gate** (12 lanes, kit cb24587, media-v55): 438 runs, 0 regressions vs pre5; the only FAILs the 2 accepted SCTE-35
  KNOWN lead-outage keys.
- **What 2.2.4 brings over 2.2.3:** the sound continues through a video-only outage (T-529) and when it comes back inside a
  video-only hold (T-535); no output PTS hole at a small label step on film / slower sources (T-504, holes part); a mosaic slot
  with a sliding phase keeps its sound in place (T-536); a stream whose labels flip bit 32 lands back by its partner (T-537); a
  starved mosaic slot keeps its sound with its pictures (T-540); `-h` lists every option and the legend names every log line
  (T-541).
- Known, not blocking: T-538 (single-input status meter decay after a new-domain hole), T-539 (design question), the T-504
  damage-era 2:1 part, a film lip-sync judge; T-533 still not exercised live.

## 2.2.4-pre7 — 2.2.4-pre6 + `-h` lists every option, the legend names every log line (T-541, text only)

**Text only, no behaviour change: the code that runs is 2.2.4-pre6's.** The release docs audit (owner 2026-11-29: "we need
to take care of these things with every release") compared `-h`, `-log-legend` and the operator guide with the code. `-h`
named 28 of the 54 options: none of the source-handling options (`-regulate`, `-start_on`, `-slot_wait`, `-wait_input`,
`-stall_min`, `-lost_after`, `-reopen_backoff`, `-hold`, `-freeze_max`, `-bars_shift`, `-bars_dim_after`,
`-fallback_rebind`, `-bind_report`), the audio rules, `-init_hw_device`, `-t`, `-ladder` or the compatibility options that
do nothing. `-log-legend` did not name 7 PTV_DIAG lines seen in the soak logs (`[PTV-ASTEP]`/`[PTV-AFLOW]`,
`[PTV-DOORDBG]`, `[PTV-RJTRACE]`, `[PTV-BANK]`, `[PTV-GATE]`, `[PTV-H0]`) or the test-only tags. Both are added; the
start-up legend (the compact one every channel prints) and every log line are unchanged, so sync_check reads the same.
Checked by the kit's `tools/docaudit.py`: 2.2.4-pre6 FAIL (33 options, 7 tags) -> PASS. The operator guide
(analysis/ptvencoder-usage.md, Confluence page 349634561 v8) is updated to this release.

## 2.2.4-pre6 — 2.2.4-pre5 + a starved mosaic slot keeps its sound with its pictures (T-540)

**T-540 — the sound of a starved mosaic slot follows its pictures again.** cow-2 MV_2x2_TruBlue in0 (2.2.4-pre5,
2026-11-28): after a regulator re-entry the source ran ~-4600 ppm with the slot's buffer empty; each picture came a little
later than the one before (up to 2 ticks late before the slot re-locks, +100 ms every ~20 s) while the sound stayed: status
lipsync +33..+48 ms (audio early) for 40 s. cor-2 runs the same mosaic on 2.2.0 and stayed within +-25 ms through the same
source events. Cause: 2.2.4-pre4 (T-536) placed the sound on the 60 s mean of the pictures' place INSIDE the pick window only;
pictures shown past it moved nothing. Now the sound follows their lateness past the mean (1/8 a picture, ~0.27 s, up to
0.5 s late; inside the window nothing changes from pre4/pre5), and a lag step takes that lateness in — 2.2.3 carried it
across the step and put the sound 50..78 ms behind the pictures at every re-lock. The slot's lipsync= meter re-seeds its
video side on the realized lag whenever this moves the sound half an audio frame (it read the 30 s picture average trailing
the ramp: -47..-59 ms with the first candidate, +24..+40 ms on 2.2.3, the ruler ~+1).

Key `mv-t540/starve` (kit cb24587, media-v55 `4e9fd1272c9e`: the production 1x2, every source 1.1 % slow, 190 s; every
10 s window within +-25 ms, every marker within +-40, the meter on the ruler): 2.2.4-pre5 FAIL (windows +51 ms, markers
+93) -> PASS (windows <= +15 ms, markers <= +36, meter -2.0 ms vs ruler +0.9); 2.2.3 FAIL (markers -75 at every re-lock,
meter -11.0 vs ruler -1.6 over the run). Also at 1.5 % slow: windows <= +14.5 ms, markers <= +31.

## 2.2.4-pre5 — 2.2.4-pre4 + a stream whose labels flip bit 32 lands back by its partner (T-537)

**T-537 — a half-wrap step is undone in half wraps.** glo-4 EPIC_MUSIC (2.2.3, 2026-11-27 02:57 and 03:22 GMT): only the
video's labels and its PCR flipped bit 32 (-2^32 ticks for 0.7 s, back, -2^32 for 0.3 s, back), right after a 3.2 s stall;
the audio never moved. The T-530 rule (2.2.3-pre4) took a step of about half the 33-bit wrap to the wrap count nearest the
other stream, but counted in whole 2^33 wraps: a 2^32 error stays 2^32 either way ('+0 wraps' when the step read just under
half). The timeline then took one step as a new domain and the return as sent: video and sound 2^32 ticks (13.3 h) apart,
lipsync= +4.77e7 ms, sync_check restarts, ~33 min with the sound lost. Now the correction is counted in half wraps: the
stepped stream lands back next to the other one at every step and nothing reaches the timeline but the real part of the
step. A whole-program step of about half (T-530) is undone on each stream as it crosses: both stay together and the
timeline sees only the small real step. Log: `[PTV-DISCONT] stream N: a half-wrap step (...) — wrap taken by the program
(+-1 half wraps, nearest the other stream)`.

Keys (kit 9f4afe8, media-v55 `4e9fd1272c9e`): `vt-t537` (sync_hwflip, T056_HW_GAP=3.2 T056_HWF_X=-4.2: the first step
just under half, as at 03:22) 2.2.4-pre4 FAIL (lip sync -47679144 ms, video PTS hole 47718 s, PIDs dark 2.5-2.9 s) -> PASS
(lip sync +0/+1 ms); `vt-t537n` (no stall, steps at exactly half) pre4 FAIL (video PTS holes up to 1 s, PCR) -> PASS with no
timeline event; `vt-t537g` (stall, steps just over half) PASS on both. The 8 T-530 keys PASS.

## 2.2.4-pre4 — 2.2.4-pre3 + a mosaic slot with a sliding phase keeps its sound in place (T-536)

**T-536 — the sound of a mosaic slot whose phase slides against the house no longer jumps after its pictures.** A slot whose
pictures walk through the pick window (a 30.00 fps source in a 29.97 mosaic, or a source clock off ours: cow-2 REVn in0, a
30.00 source at +1000..+1800 ppm) jumps back a whole picture each time it leaves the window (every ~33 s there). The sound
followed the pictures' 1/32 average (re-placed in 10.7 ms steps) and took each jump over ~3 s: +21..+29 ms on air at every jump
(the -31..-54 ms single status readings on REVn). Now the slot's realized lag is its lag + the MEAN of where the shown pictures
landed in the pick window over the last 60 s (6 bins of 10 s; re-seeded at a re-lock, not at a drift step): as a frame sync,
the error is the picture's own phase, within half a picture, and the sound is not re-placed for it. (A min/max middle was
tried first: one late picture under a loaded CPU moved it, and two mosaic keys failed in the 12-lane gate.) A slot whose phase stands still keeps its
sound on its pictures exactly, as before.

Key (kit 6481171, media-v54 `11f7402e2bb7`): `mv-t536 slide` (t536key.sh: the production 1x2 mosaic, slot 0 an exact 30.000 fps
ruler, 1100 ppm, 300 s; every slot-0 marker within +-21 ms): 2.2.4-pre3 worst +29 ms (12 markers beyond 21 ms) -> worst
-19.7 ms (4 beyond 17 ms), slot-0 sound re-placement lines 16 -> 5. All 61 mosaic keys PASS.

## 2.2.4-pre3 — 2.2.4-pre2 + no output PTS hole at a small label step on film / slower sources (T-504)

**T-504 — the film / slower-source pop path fills a small source label step with repeats.** That path pops a picture by
content time and holds it at most its cadence's residence (film: one tick extra). At that cap a picture whose slot was still
ahead — a small forward step of the source's video labels (a splice, a re-phase) — was popped and stamped on its content
index, so the output skipped the ticks between: on a 3:2 soft-telecine source a +50 ms step left a 1-tick hole on every rung
of the ladder, +120 ms a 3-tick hole (GOALS #1: never a timestamp hole). T-501 (2.2.2) fills such a step on the plain path
only. Now the same rule applies at the cap: a step under 200 ms that our own queue did not make, on a clean picture, is filled
with whole-picture repeats up to its slot (residence: house_skew and the sound do not move). `PTV_NO_VGAP_SRC=1` reverts.

Keys (kit 472cc5d, media-v53 `474ab94eeeac`): holekey `prod-t504 tele_vstep50 / tele_vstep120` (the production 6-rung ladder
on the 3:2 set with its video labels +50 / +120 ms from 120 s) FAIL on 2.2.4-pre2 on every rung -> PASS; `tele_vstep20` and the
unstepped control PASS on both; the same +120 ms step on the 30p original passes on both.

## 2.2.4-pre2 — 2.2.4-pre1 + the sound that comes back inside a video-only hold continues (T-535)

**T-535 — an audio gap inside a video-only outage no longer silences the rest of the hold.** In a video-only outage (T-529)
an audio gap of 3 s or more started the track's silence fill, and every real frame after the gap was then dropped as a fragment
of the hold (T-083) until the picture returned: a 40 s video-only hole with a 5 s audio gap at 45 s was silent for 18 s after the
sound was back. Now, while the outage is video-only (the clock's T-076 rule) and the real frames have arrived steadily for 1 s,
the fill ends as at a hold's end and they continue through the record door, placed with the house_skew of the hold's start (the
master grew it by 4.2 s while the sound was missing; without that 5 s of the hole were lost again). A sporadic fragment of a
whole-source outage is no 1 s run and is still dropped. Log: `[PTV-SRC] aN(inM) the sound is back in a video-only hold — the
fill ends after X s, real frames continue (house_skew +N ms kept from the hold's start)`.

Keys (kit c6b8e4d, media-v51 `177ebc9ef5f8`): `rich2997b-t535 / rich25b-t535 sync_vnull_40` (T056_VN_AGAP=45:5: the audio PID
nulled 45-50 s inside the 30-70 s video hole; every hole window outside the gap must be TONE): 2.2.4-pre1 code 20/38 TONE -> 39/39,
lip sync after the return +0.6 ms. 30 targeted keys (the T-529 set + Cinestar loss 100/500, storm, bursty, flapping, audio gap,
stop, blip, loss) PASS.

## 2.2.4-pre1 — 2.2.3 + the sound continues through a video-only outage (T-529)

**T-529 — a hole in the picture alone no longer silences sound that keeps arriving.** Since 2.1 (T-409) the record door held
real audio frames up to 3 s for pictures that never came; the track starved, the silence fill took over, and the frames released
afterwards (~1.25 s behind the fill) were dropped whole: a 20 s video-only hole was ~13 s silent, a 40 s hole ~32 s (2.0.2-pre8
kept the tone; spec §5.1 / T-076 say the audio continues when only the video stops). Two changes:
- The door does not wait in a video-only outage — the clock's T-076 rule (video read >= 0.5 s ago, audio read < 1 s ago).
- No reopen while the source's audio keeps arriving: the no-video read cut at 1 x `-lost_after` (30 s) no longer pre-empts the
  demux's own 2 x rule while audio flows; the LOST line says `its sound keeps arriving: no reopen while it does`. A 90 s
  video-only hole now keeps its sound throughout and the picture's return is in sync at once.

Keys (kit 8e2107b fixture judge: every `sync_vnull_*` run, the windows from the first frozen one to the event end must be TONE):
`rich2997b sync_vnull_20/40` FAIL on 2.2.3 (silent ~13 / ~32 s), PASS here; a 90 s hole 89/89 TONE, sync after the return 0 ms.
Full gate of the same code (full-t529c, kit 78c07ab, media-v48): 427 keys, 0 regressions vs pre7's gate; only the 2 accepted
SCTE-35 KNOWN lead-outage keys FAIL. Open follow-up T-535: an audio gap inside such a hold still silences the rest of the hold.

## 2.2.3 — release: 2.2.3-pre7 unchanged, version only

**Same code as 2.2.3-pre7** (adaptive-2.2 fab1f5fd15); only `PTVENCODER_VERSION` changes. Released by the written criteria
(owner 2026-11-20: "release needs to keep channels stable and in a/v sync"), not by sign-off. What makes it the release:
- **Soak of pre7** (2026-11-24 ~21:39 CET -> 2026-11-25 21:45 CET, 24 h incl. the US night) on the soak tier live-transcoder (8) +
  tmtg-cow-transcoder-1 (64) + tmtg-cow-transcoder-2 (29) = 101 channels, every one on its first start: 0 fatal, 0 rung
  divergence, 0 SELFHEAL, 0 unclean, 0 held-4 s, 0 half-wrap / timeline-wrap events, 0 calibrations; 1153 sync-check verdicts,
  0 `[PTV-SYNCCHK] STEPPED`; 0 of 101 channels beyond +-25 ms at the end. One unexpected exit = by design: cow-1
  Nothing_But_Sportz, started under the fallback while its source was gone, exited 5 for the re-probe 60 s after the source came
  back (-fallback_rebind). Every lip-sync reading beyond +-25 ms explained: source events seen the same on the 2.2.2 / 2.0.2
  controls (TVP_World corruption at the deploy minute, GBN source outage, Biohackingville audio gap, one-reading 44 ms on
  Curiosity_* / Catholic_History at a source frame loss), and the mosaic meter's one-frame readings on cow-2 REVn in0 (T-536:
  isolated -31..-33 ms samples, no correction between them, the per-track meter at -7..+1 ms; same rate on 2.2.3-pre3;
  owner 2026-11-25: not blocking).
- **pre7 gate** (12 lanes, kit 2230d28, media-v48 + v50 keys): 427 keys, 0 regressions vs pre6; the only FAILs the 2 accepted
  SCTE-35 KNOWN lead-outage keys.
- **What 2.2.3 brings over 2.2.2:** mosaic catch-up without losing the slot's sound (T-518, T-519), film through a hold
  (T-517), the mosaic sensor counts the follow delay (T-515), a mosaic lag step keeps the marker's sound with its picture
  (T-523), two mosaic slots never share a regulator port (T-526), sound through a rejoin after a video-only hole (T-503,
  T-528), a half-wrap source step keeps sound and picture together (T-530), the sensor calibration off by default (T-534,
  PTV_RSCAL=1 = on), a mosaic slot's sound stays with its pictures after a source PCR step back (T-532), a moved video
  continues the program's timeline and a move back is taken over (T-533).
- Known, not blocking: T-533 not yet exercised live (no Western Bound PID-move break during the soak; synthetic keys PASS);
  T-536 the REVn mosaic meter one-frame samples; T-529 (a video-only hole silences flowing sound, since 2.1) is fixed in the
  next dev (2.2.4-pre1).

## 2.2.3-pre7 — 2.2.3-pre6 + a moved video continues the program's timeline (T-533)

**T-533 — a video that moves to a new PID keeps the bound stream's timeline, and a move back is taken over too.** cow-1
Western_Bound_Int 2026-11-23 09:31 CST (Amagi SSAI break edges via our ingest; the cor-1 control on 2.2.2 the same, worse):
the source stepped its program clock back 120.1 s (erased: k +120.1 s), then 5 s later moved video 0x100 -> 0x1e1 and audio
0x101 -> 0x1ec with the labels going on. The audio take-over (T-484) keeps the old stream's state; the video take-over (T-387)
started the new stream from a fresh one, without k. Picture and sound ended up 120 s apart: ~30 s of silence, then the sound
placed +100..+119 s and sync_check restarts. Present in every 2.2.x. The moved video now continues the old stream: k
(wrap_off), the wrap and wall references, the edit ledger the sync check reads and the timeline path move with it
(`ptv_tl_follow`); a label difference at the move is an ordinary timeline event. A video moving BACK to a PID it left (the
break ends on the old PIDs) is now taken over the same way (`video moved to pid ... taken over in-process`) instead of being
dropped until the 30 s LOST reopen.

Keys (kit 2230d28, media-v50 `60d5496d714f`): `vt-t533 move` / `vt-t533 back` (production single input, the cap-wbint
capture with the break edge rebuilt from the production log: -120.1 s step, video+audio PID move 5 s later, b moves back
20 s after; judged by lip sync against the unmoved source by content) FAIL on 2.2.3-pre6 (content live share 0.73 / 0.69, no
reliable window after the move) and PASS here (worst -13 / -3 ms). Full gate (media-v48, 427 keys) against pre6's gate:
0 regressions.

## 2.2.3-pre6 — 2.2.3-pre5 + a mosaic slot's sound stays with its pictures after a source PCR step back (T-532)

**T-532 — a mosaic slot re-locks to the lag its pictures show once they stay late by more than 2 ticks (was 0.5 s).** cow-2
MV_2x2_TruBlue_Law&Crime: TruBlue steps its PCR back about 0.7 s every 4-10 minutes and the input regulator holds it (`PCR
jump -0.7 s — schedule continued (1.2 s held)`). At about one step in three the slot's buffer ran empty and its pictures were
shown 0.23-0.26 s past the lag for ~10 s, catching up a tick a second. The sound follows the shown pictures' lag only through
the smoothed `real` (~15 ms a second), so it played up to 0.27 s EARLY on air for 5-7 s (measured against the source), then
about +40 ms for ~8 s. Present in 2.2.2 and every 2.2.3 pre. The late re-lock (late for 1 s at real-time pace) now engages
beyond 2 ticks instead of 0.5 s; below 0.5 s it takes the lag the pictures show without adding the primed margin, so the sound
joins them at the step's boundary (`[PTV-MV] inN re-locked: picture +NNN ms (late for 1 s)`); the buffer refills as the
source catches up and the drift rules shed it later.

Key (kit 20fdf0e, media-v49 `aad0bd3dfa05`): `mv-t532` (the production 2x2 mosaic, slot 1 = the cow-2 TruBlue source capture
replayed on its recorded arrival times, 600 s; slot 1 judged against the source in 3 s windows) FAILs on 2.2.2 and 2.2.3-pre5
(-244 / -243 ms at output 156 s, 5 consecutive windows) and PASSes here (no two consecutive windows beyond +-100 ms). Full gate
(media-v48, 423 keys) against pre5's gate: 0 regressions.

## 2.2.3-pre5 — 2.2.3-pre4 + the sensor calibration off by default (T-534)

**T-534 — the sync check no longer recalibrates the averaged lip-sync sensor (lipsync=, the slow corrector).** Since
2.2.1-rc10 (T-488) every post-event sync check verdict stored `calibrated A -> B ms` = the sensor's reading minus the
check's, with no test that the averaged sensor had settled. After a loss burst it is still decaying from the event, so a
transient was kept as a permanent bias and the slow corrector (dwell 300 s + 180 s quiet) then moved the sound by it:
cow-1 Fintech_247 2026-11-23, `calibrated +0 -> +210 ms` 14 s after a 1.5 s near-total loss, the corrector steered -203 ms
and the sound ran ~0.2 s EARLY on air (measured against the source) while lipsync= read about 0. The calibration is now off;
`PTV_RSCAL=1` turns it back on (A/B only), `PTV_NO_RSCAL` is unchanged. T-488's own fix, the sync check's step as a door
actuator the corrector does not steer back (rc10), carries T-488 alone: its keys `vt-tbseed` (content worst +2.1 ms, the
-196 ms step kept) and `vt-tbsplice` (40 min, worst +20.9 ms) PASS without the calibration.

Keys (kit 0fedcf2, media-v48 `b1a91b69a32a`): `vt-t534` / `std-t534` (Cinestar 10 % loss for 200 s; every lipsync= reading
of the last 60 s within +-25 ms) FAIL on 2.2.3-pre4 and 2.2.2 (calibrated +99 ms, the corrector's reading -97 ms at the end)
and PASS here. Full gate with the calibration off (pre4 + PTV_NO_RSCAL=1, 423 keys): 0 regressions against pre4's gate;
the 12 keys that calibrated on pre4 (4 by 50 ms or more) all PASS without it.

## 2.2.3-pre4 — 2.2.3-pre3 + a half-wrap source step keeps sound and picture together (T-530)

**T-530 — a source that steps its whole program by half the timestamp wrap no longer splits video and audio.** glo-4
EPIC_BHARAT (an HLS source, the ingest copies its bytes) steps its PCR and every label by about 2^32 ticks (13.25 h, half the
33-bit wrap: `[PTV-REG] in0 PCR jump +47720.6 s`) every few hours. Each stream decided "forward or backward wrap" from its own
last label; a step that close to half lands a few hundred ms either side of it on the video and the audio (a delivery hole,
the interleave), so the two ended 2^33 apart: `[PTV-TL]` video `+95443.758 s`, the audio MUTED as off the program clock, the
wire A/V offset -15 s and a sync_check restart (00:44, 10:01, 17:52, 22:48 on 2026-11-22; EPIC_MUSIC too). A step within 10
minutes of half now takes the wrap that lands it nearest the other stream of the program, so the program steps once. The
return from a single label with bit 32 set (EPIC 22:46) lands back by the other stream as well. Logged as `[PTV-DISCONT]
stream N: a half-wrap step (... s) — wrap taken by the program`.

Keys (kit 86c3312, media-v48 `b1a91b69a32a`): `sync_halfwrap` (the whole program +2^32 - 1.26 s at 40 s and again at 85 s)
with a 1.6 s hole before each FAILs on 2.2.3-pre3 (the audio 2^33 off, MUXGUARD exit) and PASSes on pre4; with a 1.2 s hole
(the step within ms of half), without a hole and on std, and the HLS-repeat keys `sync_hlsrepeat_12` / `_2` (a hole, content
back, the audio first; one video label with bit 32 set after / before the step) PASS.

## 2.2.3-pre3 — 2.2.3-pre2 + sound through a rejoin after a video-only hole (T-503, T-528)

**T-503 — a rejoin's wait after a video-only hold no longer skips live sound.** When the source's video stops while its
sound keeps flowing, the returning first picture waits about a base cushion for its slot (T-472). Those waiting ticks were
counted into house_skew because the video was being read again, so the sound jumped ahead by up to the cushion (3.88 s at
a 4 s pre-roll) and then the next seconds were dropped as overlap: 1-3 returning pictures without their sound on every
video-null event since 2.2.1-rc4. The wait now counts as a video-only repeat, like the hold itself.

**T-528 — the silence fill never runs past the picture on air.** On sources with subtitles/teletext (record door active)
the fill after a video-only hole started from the last real frame placed, which in such a hole was before the hole; it read
up to 1.4 s past the returning sound and dropped it as overlap (1-2 pictures without sound, since 2.2.1-rc7). The fill is
now bounded by where the video is on air, so the wire stays continuous but no returning sound is thrown away.

Keys: every sync_vnull_20 (vt-nowall, rich2997b/5994b/25b/50b) now judged strictly (`T056_UNPAIRED_MAX=0`, no returning
picture may lack its beep): 5/5 FAIL on 2.2.3-pre2, 5/5 PASS on pre3. Full gate (media-v47, 414 keys): no change against
pre2 except these, the only FAILs the two known SCTE-35 lead-outage keys.

## 2.2.3-pre2 — 2.2.3-pre1 + two mosaic slots never share a regulator port (T-526), the legend explains a slot's sk (T-522)

**T-526 — two mosaic slots' regulators never share a loopback port.** Each input regulator hands its paced packets to the
input through a loopback UDP port it picks as "any free port" (bound, read, released; the input binds it a moment later).
A mosaic starts all its slots' regulators before any input binds, and the system may hand the port just released for one
slot to the next: in the 2.2.3-pre2 gate (mv01-t479) in0 and in1 both got 58697 — in1's input failed 'Address already in
use' and stayed WAITING for the whole run, in0's input received both sources mixed (6813 corrupt packets). Seen once in
2526 regulated mosaic runs, never in the fleet's logs; every build since 2.2.0-pre10 (every udp input regulated by
default) has it. A regulator now refuses a port another regulator of this process holds. Key mv01-t526 forces the
system's reuse with a test-only shim (the first two "any port" loopback binds get the same port): FAIL on 2.2.3-pre1,
PASS with the fix; every mosaic key now FAILs if two regulators report the same port. Not covered: another process taking
the port between the release and the input's bind (T-527: an in-memory hand-off instead of the port, 2.3).

**T-522 — closed as not a defect; the legend now says what `inK:sk` is.** On the 2.2.2 soak MV_2x2_RAV slot 0 (a 59.94
source in a 29.97 mosaic) showed `in0:sk` walking -0.47 s/h, read as a growing delay. Measured: the source runs ~130 ppm
fast against the box clock (pictures 59.9478/s, audio 48006 samples/s), the frame sync drops one tick per 33.4 ms of
surplus, and sk sums those drops; the slot's real delay (queue depth `[PTV-RES] in0:occ`, 56-72 pictures = 0.93-1.2 s)
stayed flat for 37 h. The legend (`-h` / start-up) now says sk is the content dropped or repeated so far, not the delay,
and that `[PTV-RES]` occ counts pictures while tgt counts house ticks (a 59.94 slot reads about twice tgt). Text only, no
behaviour change. Guard key `mv01-t522` (media-v47, every source +2000 ppm for 720 s: the true delay stays flat) PASSes on
2.2.1, 2.2.2-pre7 and 2.2.3-pre1.

## 2.2.3-pre1 — 2.2.2 + mosaic catch-up (T-518, T-519), film through a hold (T-517), mosaic sensor (T-515), mosaic lag step (T-523)

All five are pre-existing (the same on 2.2.1); four are in the mosaic, T-517 is single input.

**T-518 — a mosaic slot catching up is no lip-sync reading.** A slot that returns from an outage with its backlog at
~2.5x real time shows the backlog's pictures late while it catches up. The sensor seeded its 30 s average from a picture
still ~5 s late (`lipsync=` +5540 ms decaying over ~3 min, AmericanStories on the soak) and the same late pictures fed the
realized lag (`[PTV-MV] a0 sound re-placed +81 ms (drift)`, the sound up to 116 ms late for ~6 s on air). A picture more
than 0.5 s late is now neither measured nor a sample of the realized lag; the slot reads `--` and reseeds 1 s after its
pictures are back on their place.

**T-519 — a slot's catch-up no longer leaves its sound dark.** The returning sound starts behind the silence fill already
played; the fill ended at the first real frame and the late sound was dropped until it reached the fill's end: the slot's
audio PID dark 2.3-2.7 s and the whole mosaic's video PID 1.6-1.7 s on the wire. A real frame wholly behind the fill's
front is now dropped at the door while the fill goes on at wall pace until the sound reaches it (`[PTV-ADISC] ... resumed
N ms behind the silence already played` / `... reached the fill`); the fill waits for a re-lock only while the slot's
picture is off its place.

**T-517 — film through a hold.** After a hold's rejoin the record door placed the sound on each film picture's own
half-tick residue, which alternates by 16.7 ms on 3:2 content: `[PTV-ATRIM] input stepped back 17 ms` about six times a
second to the end of the run. The door now places the sound with the house_skew its picture was shown with plus the phase
term.

**T-515 — the mosaic sensor reads the sound's real place.** `lipsync=`, `[PTV-AVSYNC]` and the mosaic sync check read a
slot 5-15 ms early (up to ~21 ms; Curiosity +20 ms for 9 h on the 2.2.2 soak) while the content ruler measured +-2 ms:
the sound side left out the 0-1 AAC frame in the follow delay line, the video side counted a repeated picture twice and
restarted from one picture after every lag step. Both sides now measure the real place (delay line counted, each picture
once where first shown, the realized lag the sound was placed at). Reading only: nothing steers differently (the mosaic
corrector's 40 ms band was never reached, the mosaic sync check observes; arming it = T-524, 2.3). The mosaic sync check
now reaches a decision on rate-converted slots (gate: 287 "in sync", 0 "no steady reading").

**T-523 — a mosaic lag step: picture and sound skip the same content.** On a drift step down the picture skipped the
content just before the step's boundary and the sound the content just after it: a flash right after the boundary lost
the head of its beep (+33 ms for one marker, under a second). A step down now publishes its skip to both sides, the
picture across the boundary is shown at the boundary's place, and the delay line takes a frame in parts (a step up pads
exactly at the boundary). Test-only `PTV_TEST_MVSTEP_AT=K:FILE[:MS]` puts slot K's step boundaries on given flashes
(off unless set).

**Verification:** full gate on the stacked build (kit 3725e2b, media-v46, 8 lanes, `tests/results/t515/full-t523cand`):
412 keys, 0 regressions against the T-517 build's gate, 5 new keys PASS (mv02-t515, mv02-t520, mv25-t514, mv25-t523,
mv25-t523b), the 2 accepted SCTE-35 KNOWN lead-outage keys. New keys fail on the old code: prod-t518 / mv02-t518 on 2.2.1
and pre7, mv02-t515 / mv25-t514 on 2.2.1, pre7 and the T-517 build, mv25-t523 on the old code with the test hook (4 of 4).

## 2.2.2 — release: 2.2.2-pre7 unchanged, version only

**Same code as 2.2.2-pre7** (adaptive-2.2 e65b37c043); only `PTVENCODER_VERSION` changes. Released by the written criteria
(owner 2026-11-20: "release needs to keep channels stable and in a/v sync"), not by sign-off. What makes it the release:
- **Soak of pre7** (2026-11-21 ~17:13 CET -> 2026-11-22 17:17 CET, 24 h incl. the US night) on the soak tier live-transcoder (8) +
  tmtg-cow-transcoder-1 (64) + tmtg-cow-transcoder-2 (29) = 101 channels: 0 unexpected exits, 0 fatal, 0 rung divergence,
  0 SELFHEAL, 0 unclean, 0 `[PTV-SYNCCHK] STEPPED`, every channel on its first start; held-4 s only inside a source outage
  (FaithNFreedom_TV). Every lip-sync reading beyond +-25 ms for more than 10 s is explained: a corrupt source burst
  (TVP_World, the same corruption logged by the 2.0.2 control on cor-1) and the mosaic sensor's own reading error (T-514 / T-515: its sound
  position leaves out the follow delay line, so a slot reads up to ~21 ms early; the content ruler measures no real bias on
  2.2.1, pre7 or later builds), states that occur on 2.2.1 on the same channels (mosaic placement code unchanged since 2.2.1).
- **pre7 gate** (12 lanes, kit dee59fc, media-v46): 401 keys, 399 PASS, the 2 accepted SCTE-35 KNOWN lead-outage keys;
  0 regressions vs pre6.
- **What 2.2.2 brings over 2.2.1:** one emit decision for the whole ladder (T-498); no output PTS hole at a small source
  timing gap (T-501); the sound follows the shown picture inside the frame (T-499); every hold's return is classified
  (T-502); a dropped silence-fill frame moves the fill on (T-505); a gap-fill repeat never moves the sound (T-507); a lost
  picture after a hold is a repeat (T-508); the source picture period is the median step (T-512); a delay kept after a
  stall no longer breaks film cadence or walks the sound (T-516).
- Known, not blocking (pre-existing, same on 2.2.1): T-514 / T-515 the mosaic sensor reads up to ~21 ms early, T-517
  film through a hold (17 ms step-backs), T-518 / T-519 mosaic catch-up, T-523 a
  mosaic lag step can put one marker's sound a tick behind its picture for under a second -> 2.2.3 / 2.3. (T-522, a 60p
  mosaic slot's delay growing, was measured afterwards: not a defect — the walking number is the content the frame sync
  dropped from a fast source; the real delay stays bounded.)

## 2.2.2-pre7 — pre6 + a delay kept after a stall no longer breaks film cadence or walks the sound (T-516)

**T-516 — film cadence while the output keeps a delay.** After a stall of the encoder (the input still arriving, the
backlog kept as a delay: house_skew > 0) two defects stacked on film content (3:2 soft telecine). (1) Pre-existing (2.2.1
too): the cadence path judged a picture due at its content index, which under a kept delay lies behind the output cursor
for every picture — the residence never happened, film went out a picture a tick until the queue was empty, and from
then on house_skew see-sawed one tick (-1 at each 50 ms label step, +1 at each repeat on the empty queue): the sound was
cut and padded 33 ms at every film pair (AWE_Plus 1056 / PATRIOT-OAN 3654 `[PTV-ATRIM] input stepped back 33 ms` while
a delay was kept). Residence is now judged where the pictures are on air (T-508's lag), as the gap fill already is.
(2) Since T-499 (pre3): those -1 ticks sit exactly on the opposite-slip test's line (a 1.5-tick label step) and were
counted as slips while the +1 that gave them back never was, so the sound walked 33 ms late per pair — seconds within a
minute (OAN_Plus: +4.6 s and a sync_check restart). A step is now counted only while a picture phase is followed, and the
phase term holds at most one slip on its way back; a step beyond that goes into the sound. Local replay (film + a 20 s
encoder stall): pre6 sensor worst +5.1 s and 540 sound steps, 2.2.1 682 steps, pre7 worst +16 ms and 0 steps.

## 2.2.2-pre6 — pre5 + the source picture period is the median step, not the shortest (T-512)

**T-512 — one short label step is not the picture rate.** An HLS-origin source re-stamps sound and pictures together at
every segment join (WildTV, provider HLS -> SRT: -8 / -8 / +15.3 ms every 6 s, content contiguous). The T-413 learner took the
shortest picture step of each 2 s window, so after every -8 ms join it read 25.4 ms for a 33.37 ms source: for those 2 s
content_index() moved its rounding line and T-499 measured the picture phase on a 25.4 ms circle. When the join also carried
the picture across the half tick, the wrong circle read the new phase as the old one, the target did not move, and the sound
stood a whole 25.4 ms from the picture with its phase term on target — clean for the post-event sync check, which stepped it
after 2 s of agreement (cow-1 WildTV on pre3/pre4: `[PTV-SYNCCHK] STEPPED` -25 / +25 ms). The period is now the median step
of the window (lost pictures, the longer steps, are ignored as before). On the kit's source classes the median equals the
shortest everywhere except LVTV 25p (shortest 39.3-39.5 ms in 16 of 17 windows, median 40.00: the T-510 flip goes too). WildTV
capture replay: picture-phase lines on the wrong circle 44 of 169 -> 0 of 18, sync-check sensor beyond 21 ms 12 -> 2 (both at
source damage); with sync-check watches forced every 7 s: STEPPED 4 -> 0 (77 decisions). New `[PTV-SRCPER]` DIAG line;
`PTV_SRCPER_MIN=1` = the shortest step, as before.

## 2.2.2-pre5 — pre4 + every hold's return is classified (T-502) + a dropped silence-fill frame moves the fill on (T-505)

**T-502 — the rejoin classifier is armed for every hold.** The classifier was re-armed only by a video packet read while
the source state was LIVE. A return that ends as its hold ends (the source back for ~1 s: the last picture is read as the
master shows the first) left no such packet, so the next hold's return was never classified; the audio waited for the class
with its real frames buffered while the hold fill had already stopped, and the 4 s cap released them (blip1000/sync_blip_20:
189 frames held 4.1 s, the audio PID dark 4.1 s; 12 of 24 runs under 8-at-once load). A class now belongs to one hold: the
classifier is armed again when the next hold begins (g_src_hold_start, as the audio's rejoin buffer is since T-489).
Same load: 0 of 40.

**T-505 — a dropped silence-fill frame moves the fill on.** The T-478 snapshot ("keep what a frame dropped whole at the
door replaces") was also taken for the track's own silence fill. When house_skew stepped back under a running fill (the
video back on its content after a run of repeats: +240 ms -> 0) each fill frame fell behind the door, was dropped whole and
"restored": the fill's label never advanced and every later quantum was dropped too, until house_skew moved again or a real
frame came (Cinestar 10 % loss: 1.4 s on every run plus 0.5-2.1 s by chance; the audio PID dark up to 2.3 s, 6 of 24 runs
over the 1.5 s bar). The snapshot is now taken for real frames only, so a dropped fill frame loses exactly the step and is
back at the door: std-cin/loss_100 audio dark 1.2-2.3 s -> 0.46-0.51 s, largest ATRIM 1386-2290 ms -> 240 ms, 0 of 40.

## 2.2.2-pre4 — pre3 + a gap-fill repeat never moves the sound (T-507) + a lost picture after a hold is a repeat (T-508)

**T-507 — a residence tick does not move house_skew.** Since pre2 the T-501 gap fill (a repeat into a small source timing
gap) occasionally made the sound step back one frame and forward again ~2-3 s later (`[PTV-ATRIM] input stepped back 40 ms`
+ `[PTV-ACOMP] ... click risk`; sandbox PATRIOT-LVTV_Portugal 16 times in pre2's log, twice at a seam crossing in pre3).
house_skew was derived again on every tick; on a residence tick (cadence hold, a gap fill's repeat) that assumed the held
picture's label still rounds to the tick it was shown on. When the learned source period (T-413) crosses the tick length
(LVTV 1080p25: 39.5 <-> 40.0 ms) content_index()'s decision line moves 0.24 ms; a label next to it then counted as content
one tick on, and that one fill tick published -1 tick of house_skew. Now a residence tick keeps the value the tick that
showed the picture published. Media-v44 LVTV 400 ppm walk: sound steps 2 -> 0, lip sync unchanged.

**T-508 — a small picture gap is filled at the pictures' place on air, also while the output keeps a delay.** After a
BURST hold the output keeps the bank (house_skew +4.4 s); a corrupt picture ~28 s later left a one-picture content gap that
the gap fill never saw (it compared the content index with the output cursor), so the picture was leapt: house_skew -33 ms
and the sound cut 33 ms (`[PTV-ATRIM]`), in pre2 and pre3 alike. The fill now measures a small gap (< 200 ms, no queue drop)
against where the pictures are on air (`vg_lag`: ticks on air past the content index, kept on residence ticks, cleared after
a tick with no picture of its own), so the lost picture is a repeat at any kept delay: house_skew, the record and the sound
do not move. Larger damage-era gaps keep the content-index rule (the kept delay absorbs an outage). Hand-over key (6 s
hold after a +18 ms step): 4 of 4 PASS (pre3 1 of 6).

## 2.2.2-pre3 — pre2 + the sound follows the shown picture inside the frame (T-499)

**A sub-frame step or a slow walk of the source's picture timestamps no longer moves the lip sync (T-499, GOALS #2 / #6).**
The house shows a picture on the nearest tick, so it is on air r = tick − label away from its label (up to half a rounding
period P: ±16.7 ms at 29.97, ±20 ms at 25); the sound was placed on its label exactly. A splice that re-phased the picture
labels (Biohackingville +18.6 ms; the −14 ms injection) or a 12 ppm label walk (PATRIOT-LVTV_Portugal: +12 → −20 ms in an
hour) therefore moved A/V by up to P/2 with no event line, dup=0, hs=0. Now:
- the master measures r of every fresh picture (label arithmetic only — feed-forward, no loop) in half-second windows on
  the circle of P; a window whose pictures agree (resultant ≥ 0.9) is coherent; after two in a row the target is
  **F(phase)**: the phase itself, falling linearly to 0 in a 2 ms band next to ±P/2. +P/2 and −P/2 are the same point (the
  picture moves one tick there), so the target is continuous when a walk crosses it: the sound never makes a step, and the
  error stays within ±P/2 (it is 0 outside the band);
- each transcoded track adds its own copy of the target at the house_skew door, moved by at most 2 ms per second of audio
  (4 for the part beyond 20 ms, and while the phase is in the band next to ±P/2): a soft resample, output labels stay
  sample-counted. A pause in the arrival never makes it jump; only a real restart of the track's sound (first frame, the
  end of a hold, a rebuilt audio path or decoder, the record door) starts on the target. Not on the record door (its
  placement holds the phase already), fills, copies, the mosaic;
- not followed (target 0 = the 2.2.1 placement): no coherent window for 5 s (film cadence, rate conversions, no pictures:
  a hold), and a source that slips whole pictures faster than the sound can follow inside P/2 — two slips the same way
  within P·(P/2 − w)/(w · 4 ms/s) (61 s at 30 fps = 545 ppm, 90 s at 25 fps = 444 ppm; 30.00 → 29.97 is one per 33 s):
  decimation leaves the sound continuous. A slip is a phase move whose short way round goes through ±P/2; a splice
  across 0 is none. The estimator restarts when the rounding period changes (T-413 learned / cleared, slow / film path);
- a house_skew step that comes with the opposite whole-tick move of r (a slip or sub-frame step shown as a repeat because
  the queue was empty) is taken out of the track's term in the frame whose door applies that step, then slewed back;
- both sensors and [PTV-AVSYNC] count the term as an actuator (lipsync= and offset read the true rest); the post-event sync
  check waits while a track is more than 3 ms from its target ("the sound is following a picture phase move").
Stats: `vph=` (the target, ms) after `fqhw=`. Log: `[PTV-VPHASE]` one line per move of 5 ms or more (at most 1 / 60 s):
'the pictures' place on the house grid moved …' or 'the picture phase is not followed: <why> …'; the rest under PTV_DIAG. `PTV_NO_VPHASE=1` reverts; `PTV_TEST_VPH_BIAS=<us>` (test hook) adds a bias to the target.
The video axis (content_index, house_skew, decimation / repeat, T-498, T-501), copied audio, captions and SCTE-35 are
unchanged.

## 2.2.2-pre2 — pre1 + no output PTS hole at a small source timing gap (T-501)

**A forward step in the source's video timestamps of less than 200 ms no longer leaves a hole in the output video PTS
(T-501, GOALS #1 / #6).** Sandbox 2026-11-18 (2.2.1): PATRIOT-LVTV_Portugal's output had 8 one-tick + 1 two-tick holes in 2
min where its video label walk crossed the rounding line; Biohackingville a 3-tick hole at a splice's +118.67 ms label
step. A clean frame whose content index jumped past the next tick was stamped on its index (the monotonic guard only catches
backward), so the output skipped ticks; the T-083 gap fill (repeat the held picture up to the frame's slot, residence —
house_skew and the audio do not move) acted on damage-era frames only, because T-084 showed that filling a gap our own
queue made (drop-oldest in a backlog) holds the cursor against the cushion servo. Now a gap under 200 ms (the T-413 "a gap"
line) in front of a clean frame is filled too when this rung's queue dropped nothing since the previous pop (the gap is the
source's timing); a gap our queue made, or a larger one, keeps the leap. Details from the review (independent agent):
- the drop-oldest is counted BEFORE the drop takes effect (push_frame_q), so a gap our own drop made can never be read
  with the old count;
- on a 2:1 source the surplus picture shown while the next one is parked is a repeat on air: residence too, so
  house_skew (and the audio) cannot step one tick for one tick;
- these repeats count as pd= (residence), not dup=, and do NOT feed the [PTV-VFILL] "source frames lost/corrupt" warning;
  under PTV_DIAG one line per 60 s counts them ('N picture repeat(s) into source timing gaps').
The T-498 followers copy the repeats (the master's record carries fresh=0 / pd=1 with the same picture serial).
`PTV_NO_VGAP_SRC=1` reverts. Not covered (follow-up): the film / slow-arm pop path (pulldown, >= 1.5-tick sources).
Key: an injected +20 ms video label step (bio_clean1852) and the real Biohackingville splice capture: 2.2.2-pre1 a 1-tick /
3-tick hole, pre2 every output PTS delta one tick.

## 2.2.2-pre1 — 2.2.1 + one emit decision for the whole ladder (T-498)

**Every rung of an ABR ladder shows the same source picture on the same output tick, always (T-498, 2.2.2).** Each rung
ran the house clock's emit logic on its own frame queue (own tick phase, own non-blocking pop, own monotonic guard). At
a delivery starvation every rung decided its own repeats, and a lower rung could end up showing the same picture one or
more ticks away from rung 0 until a later starvation moved it again. house_skew, the picture record, the sensors and the
shared audio all follow rung 0, so on that rung lip sync was off by whole ticks while every sensor read 0 (cow
Nothing_But_Sportz lowest rung +30 / +36 ms; local replay of a 300 s capture with 8 feed pauses of 2.0-2.7 s: 2.2.1
diverged in every run on at least one rung, by -30, -60 or -90 ms for 30-135 s). Now the decision is made once, before
the ladder (the HLS authoring / CMAF alignment rule): the master rung alone runs the clock (cadence hold, decimation,
gap fill, rejoin park, hold pictures, all unchanged) and records per tick which picture it shows (the decode thread's
picture serial, frame metadata `ptv_seq`, + its source time), on which tick, and in which form (the picture, the
rendered hold picture, black). The other rungs emit from that record: their own scaled copy of that picture, stamped
with the master's tick. Pictures the master passed over are dropped; a picture not yet shown waits; a picture a rung
does not have (its queue dropped it) is a repeat of its last one for those ticks only. The master never waits for a
follower; a follower runs behind by its own encode time, waits for a picture only while the decode thread is still
handing it out, and a rung further behind than its frame queue holds skips those ticks (as its own clock did by content
time). The mosaic composes once and is unchanged. `PTV_NO_RUNG_FOLLOW=1` reverts to a clock per rung.
Log: `[PTV-RUNG]` (legend) — WARNING `rung N fell behind rung 0 by more than its frame queue — K tick(s) skipped` and
`rung N found none of rung 0's pictures in its queue for 2 s`, each at most once per 10 s; PTV_DIAG: `rung N: K tick(s)
in 60 s without rung 0's picture`. The default log of a healthy ladder has no new line.

## 2.2.1 — release: 2.2.1-rc13 unchanged, version only

**Same code as 2.2.1-rc13** (adaptive-2.2 25be11cc9d); only `PTVENCODER_VERSION` changes. What makes it the release:
- **Soak of rc13** (2026-11-17 ~21:00 → 11-18 15:35 CET, 18.6 h) on the soak tier live-transcoder (8) +
  tmtg-cow-transcoder-1 (64) + tmtg-cow-transcoder-2 (29) = 101 channels: 0 cores, 0 program exits, 0 sync_check
  restarts or desync verdicts (the one standing error = TMTG_Earning_Calls, source gone); RSS max +7.1 MB/h and falling
  (a mosaic, 1024 -> 1155 MB), threads and fds flat on every channel. 24 source returns, all clean (the hold fill ends
  2-5 s after the picture returns, the post-event sync check in sync within +-25 ms); T-489's case confirmed on air.
- **rc13 gate** (12 lanes, kit 41b036c, media-v39): 382 keys, 380 PASS, the 2 accepted SCTE-35 KNOWN lead-outage keys;
  0 regressions vs rc12; T-489 key `sync_blip_20` rc11 FAIL / rc13 PASS.
- Known, not blocking (2.3): T-496 a mosaic slot takes 30-60 s to re-sync after a small source step (pre-existing, also
  2.2.0); T-497 one-frame audio lag on PATRIOT-Outdoor that the sensor does not see (+31 ms, steady, no drift).

## 2.2.1-rc13 — rc12 + the post-rejoin audio buffer armed for every hold (T-489)

**A source return that is too short to end the audio's hold fill no longer leaves the next hold's return counting the
hole twice (T-489, 2.2.1).** cow-1 TVP_World, rc11 sandbox 2026-11-17: after a 320 s loss the source came back for ~1 s,
then went away for 25.6 s more; at the second return the audio entered the resampler +26 s ahead (the hole counted twice:
the label jump plus the house_skew the hold had grown), ~30 s without sound and ~19 s of extra latency kept until a
restart; an earlier 315 s loss gave +317 s and 295 s of silence. Cause: the buffer that holds the returning audio until
the rejoin's house_skew is shown was armed only when a fill started from zero; a real frame fed while the fill ran but no
hold was declared (a short return, or the seconds between the fill's start and STALLED) released it, and the fill went on
into the next hold. Now it is armed again at the start of every hold; frames still buffered from the short return are
pre-hold content the fill covers and are dropped (the existing `real frames during the hold are dropped` line). No new
log line. Kit: `sync_blip_20` (a hold, the source back for T056_BLIP_MS, a second hold of 20 s): with a 2.5 s return rc11
FAILs (ACOMP +20978 ms, 20 flashes without their beep), 1 s and 5 s PASS.

## 2.2.1-rc12 — rc11 + copied subtitle tracks follow the source's PMT (T-493)

**A copied subtitle track takes its language and page data from the source's current PMT, not only from the PMT seen at
start (T-493, 2.2.1).** glo-2 2.2.0, NOCTOCODE GB_News / Euronews AI subs: the encoder started while the source came back
from an outage; the source's first PMT gave a language for one of twelve DVB subtitle tracks, the full PMT came 62 ms
after the bind — eleven tracks went out as "und" (and with the muxer's default page ids) until a restart. Now: when the
source's PMT says something new about a copied subtitle track (language, subtitling type / composition and ancillary page
ids, teletext pages, hearing impaired), the outputs carry it and the output PMT version goes up so receivers read it
again. The PIDs stay as planned at start. Not when `-metadata` or a selection rule set the track's language. A track that
first appears in a later PMT is still not added (unchanged). New log lines: `[PTV-SRC] inK pid 0xP (codec): the source's
PMT says LANG (was OLD) — the output follows` and `[PTV-MUX] output PMT version a → b: N copied track(s) take the source's
language / page data`. Kit: gate28 `vt-cin/pmtlate_15` (media-v39: cap-cinestar with three subtitle PIDs listed language-
less until content 15 s; judge LANGS = langcheck.py, the output's last PMT carries the source's languages and page data):
rc11 FAIL (hrv + und und und), rc12 PASS; an output PMT version change with the same PIDs is accepted only as the
encoder's own `[PTV-MUX]` line.

## 2.2.1-rc11 — rc10 + the sync check's picture times on the exact clock (T-491)

**The post-event sync check no longer steps the sound late on 29.97 / 59.94 channels (T-491, 2.2.1 blocker).** Sandbox
rc10, live TruBLU measured on content against its source: the sound +67 ms late, then +107 ms after one more step — the
sum of the check's STEPPED values; cow-1 TruBLU / WildTV the same, while lipsync= read ~0 (the rc10 calibration had set
it to the check's reading). Cause: the check pairs each sound frame with the picture of the same label and kept each
picture's output time on the integer tick (33367 us for a 29.97 frame of 33366.67 us), the one output-time map left off
the exact axis: its reading crept +10 ppm (+1 ms per 100 s) while air stayed put, and at the next splice beyond 25 ms it
was stepped onto air. Now the exact axis, like every other map (and the mosaic). Replay of the live capture: the reading
stays at 0 (rc10: 0 -> +20 ms in 20 min), the splices read +0 ms, air within 3 ms. Logs: no new or changed lines.
Kit: gate28 vt-tbsplice judges VDRIFT (sensorcheck --vdrift: the check's picture lag does not creep between events,
<= 3 ms per segment; rc10 +4 ms, rc11 +0) and SCREAD (sensorcheck --screads: its post-event readings within 20 ms);
the gate's lanes share one key queue. Known, not a blocker (T-492): after a splice that is not a whole
number of frames the check reads the pictures' sub-frame tick phase (up to one frame, constant).

## 2.2.1-rc10 — rc9 + the post-event sync check's step reaches the air; the slow corrector acts on drift only (T-488)

**The audio no longer walks away from the picture at every source event (T-488, 2.2.1 blocker).** Sandbox rc8, TruBLU and
WildTV: the sound ~4 s early on air after 8 h (measured on content against the source), growing ~0.5 s an hour, while
lipsync= read ~0 between events. Cause, measured on a replay of the real capture: the record door (2.1 T-409 — the sound
placed where the video showed the same content) replaces glue_off and stays on for good once frames wait in it, so the
sync check's step (rc6) was booked by both sensors and never on air; lipsync= then read the booked step as an error and
the slow corrector, whose corr IS on air, steered it out — one more step's worth at every event. Now:
- the step is a door actuator beside corr (on air on every path; both sensors read it as they read corr);
- at every sync-check verdict (single input) lipsync= and the corrector are calibrated to agree with the verdict, so the
  corrector keeps drift only (rc6's design). PTV_NO_RSCAL=1 disables the calibration.
Replay of the real TruBLU splices: a corrector offset present at the splice stays on air on rc8 (+194 ms), the step
removes it with rc10 (+1.7 ms). Logs: the calibration line under [PTV-SYNCCHK], cal= on [PTV-RSYNC], [PTV-VMDOOR] (DIAG).
Kit: contentsync.py (lip sync on content against the source itself, any capture), sensorcheck --fight, gate28
vt-tbsplice (40 min of the real splices) + vt-tbseed, media-v37 (cap-trublusplice).

## 2.2.1-rc9 — rc8 + the legend and help made true to the code (T-487)

**Logs only, no behaviour change.** The operator-guide rewrite read every log line against the legend
(`-log-legend`) and found lines the code prints that the legend did not explain. The legend now covers them: the
`[PTV-SRC]` returns (renumbered / incomplete / without its declared SCTE-35), the in-process PID and codec moves (video
and audio moved to pid, audio pid flows again, decoder swapped, SCTE-35 appeared on the declared PID or NOT on the
output), the damaged-input hold end and every exit line (exiting 4, exiting 5 under the fallback start, PROBING, the
`-wait_input` give-up); `[PTV-REG]` 'PCR moved' and 'no PCR in 5 s'; `[PTV-AF]` and `[PTV-CONV]`; the single input's
`[PTV-REOPEN]` lines; the mosaic's per-slot `cc=` and which fields its line does not carry (src= except the start-up
heartbeat, hs=, cf=, unreg=, dlvdrop=). `cf=` says when it is shown (locked or beyond 500 ppm; every line while a
regulated input's PCR measure is valid) and that the follow arms at 5000 ppm + 2 standard errors with a measure at most
30 s old (rc8). `-h`: `-pid_plan` describes v2 as the default (it showed the v1 packed layout), `PTV_VIDEOQ` default 512.

## 2.2.1-rc8 — rc7 + the rc7 review's fixes (Fable 5.2) and TruBlue's loop splices

**Loop splices keep lip sync again (TruBlue, rc7 regression).** rc7 erased each stream of a joint backward step by its own
step (a85) — right for a stitched source's sub-second relabel, wrong at a cut or loop splice where each stream was cut at
its own point: TruBlue's ad-insertion splices step the audio 65-165 ms off the video every few minutes (the outgoing
audio runs 47-97 ms past its last frame, Metropolitan capture), rc7 left the sound -219 / +208 ms off (keys
sync_loopsplice_120 / vt-loopov). The per-stream erase is now bounded to a sub-second joint step; a step of seconds takes
the program erase as in rc6. **The per-stream erase is sensor-neutral** (a judged relabel): the sync check no longer
steps it again (rc7: "STEPPED +35 ms" after each a85 erase). **The audio PID take-over (T-484) needs evidence of a move:**
the video flowing, the new stream born after the bound one's last packet, a mapped bound stream, the same language when
both carry one, the first match — a paused PID with added PIDs present is no move (key apause; rc7 took 0x102 over).
**The PCR clock follow (T-471) arms only when the rate clears 5000 ppm by 2 standard errors of its fit**, and a measure
older than 30 s is none. A mosaic slot that comes back with added streams is retried as in rc6 (type-only check there).
The door trim keeps its 15 s cap while a trim is under way. DIAG [PTV-LIPSYNC] returns to -- without a pairing.

## 2.2.1-rc7 — rc6 + PCR-locked clock follow (T-471), sync_check-safe logs (T-486), reshaped / renumbered return (T-476, T-484), no frozen picture after bars (T-474), continuous audio in stall storms (T-478)

**The source clock is locked on its PCR, in front (T-471, owner: the professional way).** The input regulator measures the
source clock against ours from its PCR — the earliest packet of each 2 s against its PCR (delivery only delays a packet),
a least-squares line over the last 16-60 s, used only when the minima do not scatter (burst delivery, a wandering PCR stay
on the old path) — feeds it forward into its schedule (the hold stays D) and the house clock follows it at once beyond
5000 ppm. A 1.9 % fast / 1.5 % slow source locked in 10-15 s instead of 3 min; the delay moved +0.21 / -0.21 s instead of
+2.2 / -1.2 s. Unregulated inputs and mosaics keep the video estimate and its 2 min rule (T-090).
**Logs sync_check can trust (T-486, Fable 5.2 review of every line).** lipsync= no longer shows an adopted own-clock
offset (rc5/rc6 printed +10313001 ms in sync — sync_check's PIN probe would have restarted the channel; 8 gate keys).
The sync check pairs audio with the picture shown nearest it after a backward clock step (it read -11680 ms with the
content in sync). STEPPED lines print the sensor's value; async= is not fed by a step; [PTV-LIPSYNC] (DIAG) is the paired
offset; texts that described removed behaviour corrected; the legend covers every always-on tag; long log calls are no
longer cut under PTV_LOG_TS.
**A source that comes back reshaped rejoins in-process (T-476).** A new picture size is fitted like a mid-stream switch,
an added track is ignored, the mapped streams keep playing; exit 4 only when a mapped stream is gone or changes
codec / type / language. **A joint backward step is erased per stream** when one stream's own step differs (a85 +105 ms).
**A rejoin's queued pictures get the slots after the prime (T-472):** vt-holes -240 → -80 ms.
**A source that comes back with every PID moved keeps its sound (T-484).** The video's PID move was followed in-process,
the audio's was not (silent for good): an audio stream that starts delivering while a bound one of the same codec has been
silent 2 s is taken over on the same track. **No frozen picture after the bars (T-474):** after a kept hole the decoder
input waits for a keyframe — the first returning P-frame decoded against the pre-outage reference and showed the old
picture once. **The audio PID never goes dark in a stall storm (T-478, owner: professional behaviour):** returning audio
behind a fill no longer moves the door back (the played span is trimmed, up to 15 s while / right after a fill) and a
frame dropped at the door does not stop the fill: 1.5 s dark → 0.26 s. **The sync check pairs no picture shown > 5 s
from its sound; a damage span keeps the whole pictures inside it** (an own-clock audio was adopted 40 ms early).

## 2.2.1-rc6 — rc5 + the sync check corrects A/V once after an event (T-480 step 5, the golden rule)

**A/V sync perfect again within seconds of a clean source (owner's golden rule).** rc5's [PTV-SYNCCHK] now acts: once the
source has been clean for 3 s and the readings agree for 2 s, an offset outside +-25 ms and within 5 s is stepped out
ONCE per event (the audio's door labels move by the reading; the [PTV-ANCHOR] algebra retires it exactly). A real audio
repeat of 341 / 512 ms is corrected 4.1 s after the event instead of by the slow corrector 4-8 minutes later; the slow
corrector keeps drift only. Not stepped: an erase whose audio could not tell a relabel from a repeat (a steady tone,
silence — T-087: a relabel never moves the audio), offsets beyond 5 s, and mosaic slots (they log what they would do;
no mosaic key yet). PTV_NO_B2STEP=1 = rc5 behaviour (observe only).
Kit: T056_GOLDEN=1 judge (A/V within +-25 ms from 10 s after a clean source), keys rich2997long-t480g arepeat_300 /
arepeat_600 / arelabel_600 + std-t480g arelabel; identify() drops an isolated chance flash match.

## 2.2.1-rc5 — rc4 + audio off the program clock is muted (T-480), the sync check (observe), lipsync= after an adopted offset, a clock step right after an outage (T-481), GPU memory bounded (T-482), the rejoin park (T-472)

**Golden rule (owner 2026-11-14): A/V sync perfect again as soon as possible after any interruption.**
**An audio whose clock leaves the program clock while pictures run is muted (T-480).** Like a frame synchronizer: silence
until it is back on the program clock; still off steadily after 10 s (or when the await ends) its offset is adopted —
at most 10 s of silence, never a silent channel. The rule that repaired a single-stream step on the stream ("a clock of
its own", rule B) is deleted: measured over 2-3 days on the sandbox it fired 19 times, never on a real own-clock audio
(TruBLU joint splices, Adrenaline+ = T-475, RAV = T-479). TruBLU-type splices: no silence. PTV_TL_NO_MUTE=1 reverts.
**lipsync= no longer reads an adopted offset as desync.** It read +10313001 ms for 50 s while in sync on air, which would
have made sync_check restart a channel that was right.
**Sync check after an event (observe only).** Once the source is clean after an event, [PTV-SYNCCHK] logs the offset a
bounded correction would step out; nothing is changed yet (step 5 arms it). PTV_NO_SYNCCHK=1 off.
**A clock step right after an outage is one program event (T-481).** Input silent ~3 s, then video + PCR +3 s and the
audio's +3 s a moment later: the audio had kept the outage's hole alone first and the video's step went out "labels as
sent" — a 4.6 s video PTS hole (2.2.0, rc4). The audio's own kept hole now counts as the partner: kept 3.0 s, erased 3.0 s.
**GPU memory bounded (T-482, owner).** The frame queues hold GPU pictures (after hwupload / scale), one per rung, and the
CUDA pools never shrink: fleet VRAM = 315 MB + 12.2 MB x the deepest the queue has been (194 channels, r = 0.99); a stall
with a catch-up burst parked 160 pictures there for good (cor-1 after 600 h: median 2.2 GB a channel, 0.9 GB after 6 h).
The decoder now waits while the master queue holds the setpoint + 8 ticks: a backlog stays compressed, nothing is
dropped, latency and lip sync unchanged. PTV_FQ_BP=0 reverts.
**Rejoin (T-472).** A LIVE LOSS / NEW DOMAIN return's first picture waits one base cushion; no RE-PRIME while no video
arrives for 0.5 s (PTV_REPRIME_QUIET=1 reverts).
Logs: every [PTV-TL] line names its input / slot (in%d).
Kit: T-479 ~3 s all-source holes (single + mosaic), designed-mute judge (--mute-ok), aflip60 / tl003 / vfirst keys,
T056_SENSOR_AFTER, T056_FQHW_MAX + T-482 keys.

## 2.2.1-rc4 — rc3 + an ABR size switch survived (T-469), a source without audio carries silence (T-470), the PES tail after bars (T-474), the rc2 regression after outages (T-475)

**After an outage the T-463 rules stay out (T-475, a regression since rc2).** After an input silence of the stall class
(>= 3 s, ended <= 3 s before the event's window) or while the input holds, the video-decides-alone rule, the await and an
audio's "clock of its own" no longer apply: the source returns or restarts and the rules up to rc1 decide. rc2/rc3
repaired a 12 s hole's audio return as a clock of its own (lip sync −11.9 s for good, audio dark 11.5 s; 2.2.0 and rc1
were right) and a source restart after a stall (cow-1 Adrenaline+ under rc2: lip sync +65 s until the next restart).
**A picture-size switch is survived (T-469).** An adaptive-bitrate origin (glo-3 Stingray: 256x144 … 1920x1080) switching
renditions then stalling restarted the channel (exit 4, ~40 a day): the hold repeated the last decoded picture before it
was fitted to the graph's size, and production's CUDA hwupload rejected it. The freeze picture is now the fitted one; the
first two pictures of a new size (dropped until three in a row confirm it) keep their place with a repeat of the last
picture shown — no 0.12 s video gap at every switch — never while holding, keeping the damage mark, without captions.
**A planned audio track that never decodes carries silence (T-470, owner).** A source sending no audio (glo-4
Black_Headline_News for hours) gave a video-only output and a watchdog restart every 7.5 min. When a planned track has
decoded nothing while the video flowed 3 s (PTV_BORN_SILENT_MS, 0 = off) it is born silent on the house axis; real audio
joins on its content time in lip sync. Single input; mosaic slots follow.
**After bars, no old picture flashes back (T-474).** The pre-gap PES tail lavf hands out with the first post-gap packet
ended the hold and showed the old frozen picture between the bars and the returning content; it now keeps its time and
carries the hold picture. Residual: a return in a new rendition keeps one such picture.
Test parity: -init_hw_device videotoolbox gives a hwupload graph its device (macOS stand-in of the CUDA path).
Kit: production-scan keys (cap-zenlife, cap-bhn, size switches with holes / stalls / loss / captions, holes, born-silent
join, outage restarts), judges graphsize / stalecheck / ccdup / hscheck, --abs-baseline-ms.

## 2.2.1-rc3 — rc2 + the await follows the content (T-464) + a small forward step of the video alone (T-466) + damage at a step judged at its open (T-467)

**The awaited audio is judged against where its paths are now, not where they were (T-464).** Found by a code review of rc2,
each case reproduced by a gate key first. rc2 compared a returning packet with the path ends frozen at its last packet:
after a 3 s step back an audio silent 2 s returned on the new clock, read as old content, went out on the old offset and was
repaired as a clock of its own after 5 s — lip sync −3 s for good (vt-apause); forward, an audio on its own clock that paused
4.2 s on an 8 s step read as crossed (vt-ap-ownp, −8 s). Both paths now move on by the video's content progress since the
audio's last old packet (never more than its own silence + 0.5 s; not the wall — a burst or stall moves the wall, not the
labels); a packet on its own old cadence without a silence of its own is old (a video stall, a coarse interleave), after one
it is judged by the content (vt-apause3: silent exactly the step, landing on the old cadence). A second program event inside
the 5 s await (a second restart) re-awaited the audio with only its own step on its awaited path (vt-v2: 3 flashes without
sound): an awaited audio now takes every later event — its awaited step and reference move by the step without its kept part,
its old offset by the event's move; the await ends only on a near-exact return (< 150 ms).
**A forward clock step of the video alone shorter than the window's wait + 2 s (T-466).** Rule C's veto "the audio flowed into
the span the step skipped = the video's own hole" read the audio's old-path end after the window had waited for it (1.94 s):
a 3 s step of the video with the audio on its own clock went out "labels as sent", lip sync −3 s for good (vt-ap-own). The
veto now uses the audio's path end when the window opened (a real video hole: it had flowed up to the new labels already).
**Damage at a big step is judged where the event began (T-467, pre-existing since 2.2).** The window of a big step waits up
to 3 s for its partner; the damage test counted from its close, so the corrupt datagram at the step aged out in a long window
and its lost picture was erased with the step — an audio on its own clock +40 ms late for good (vt-ap-ownp: the audio silent
inside the window; its control with a shorter window kept the picture). The damage flag and the keep floor's "audio
undamaged" test now count from the window's open, as the damage span already did.
Kit: 7 keys (vt-ap-ctl / vt-ap-own8 controls, vt-apause, vt-apause3, vt-ap-ownp, vt-v2, vt-ap-own; media-v23) — rc2 FAILs
the 5 repro keys, rc3 passes all; T-465 (kit only): id3check no longer counts an item at the judged window's edge as extra.

## 2.2.1-rc2 — rc1 + a source clock step taken by one stream at a time (T-463) + copied AC-3 after a clock step

**A source clock step that video and audio take at different moments is one consistent offset (T-463).** The 2.2.1-rc1 soak,
2026-11-12/13: PATRIOT-World_Harvest_Television (cow-2) — the source restarted its clock −41789 s, the video first, the audio
0.5 s later after a +0.12 s hiccup of its own: the hiccup read as a crossing of its own closed the window on the video alone,
the video went out "labels as sent" → hs +8.6 h and growing, ~12 dups/s, the audio packets dropped by the mux guard, RSS
+2 GB once. Fashion (live-transcoder) — the source's audio alone moved to a clock 10313 s ahead for 3 s while the pictures ran
on: padded as a 10313 s audio loss → hs +10313 s for good, RSS +2 GB once. Now (`ptvencoder_timeline.c`):
- the video decides a big step (back, or forward beyond its own silence) alone, whoever opened the window; an audio that has
  not crossed with it is awaited on its new path for up to 5 s — its old-path sound goes on on the old offset (continuous
  sound), its crossing is taken as it comes; one that never crosses keeps a clock of its own (repaired on the stream);
- an audio stepping alone by more than 2 s while the pictures run on is a clock of its own, not loss: repaired on the stream,
  decided as soon as its new run has gone on 0.3 s (no 1.8 s partner wait — in a mosaic the wait cost the other slots 150 ms
  of sound); its return leg undoes it exactly; a video following by the same step undoes it with the video's program event;
  a forward one only beyond the stream's own wall silence (+ bank / deep prime): a dead audio PID is loss, padded as before;
- the clock-step repair is kept apart from the small-relabel repair (its bound and return leg never touch it); a video hole
  under damage keeps whole lost pictures (floored, not rounded) when an un-stepped audio flowed through it.
**Copied AC-3 dead after a joint clock step (pre-existing, found by the new key).** The copy gap watch measured "silence"
from the last release; copies queued for the video (stamped where the video shows their content) read as absent after the
event's window + keyframe wait + cushion, the fill ran ~1 s ahead of the real stamps and every real AC-3 frame was dropped
at hand-back / as overlap, for good (measured dts − fill_end −0.97 s steady, 34–52 queued). A copy with packets queued for
the video is no absence (`ptvencoder_demux.c`).
Kit: 22 keys (scenarios `sync_vfirst`, `sync_aflip`, `sync_audio_gap` cut position; media-v18) — rc1 fails the PWHT,
Fashion, audio-late, audio-first, no-wall and copied-AC-3 keys; rc2 passes all of them and the T-451/T-431/T-433 keys.

## 2.2.1-rc1 — 2.2.0 + the buffer of a rate-halved channel counts content, not pictures (T-461)

**`-r max:30` on a 59.94 / 50 source keeps its full 1 s cushion (T-461).** cow-1, 2026-11-12 (first production use of
`-r max:30`, 2.2.0): the frame queue holds SOURCE pictures — two per output tick when the house runs at half the source rate —
but the occupancy servo, the bank margin, the start-up prime and the stats line counted one tick a picture. The servo read
twice the cushion and ran the house fast until the queue held half of it (RAV, Rsbn, Daystar_esp, Adrenaline+, Lindel_TV:
~0.5 s of content for the ~1 s target, servo pinned at +6000 ppm while it drained); the prime stopped at 0.5 s; `wucr_buf=`
showed twice the real ms. Now a queued picture counts as its share of a tick (the learned source period, as content_index()
uses) whenever the source runs more than 25 % faster than the house; every other channel counts as before.
Local A/B (Daystar_esp capture 720p59.94 over UDP, x264 2 rungs, 10 min each), mean content queued: 2.2.0 59.94 out 1.00 s,
2.2.0 `-r max:30` **0.52 s** (min 0.23), 2.2.1-rc1 59.94 out 1.00 s (unchanged), 2.2.1-rc1 `-r max:30` **1.02 s** (min 0.78);
start-up prime 0.5 s → 1.0 s; 0 dup, 0 drop in all four. Mosaics were not affected (a slot's depth is already in content).
**Targets fit the queue at 2:1.** The base / raised cushion tiers and the prime were capped at the queue's capacity − 8 as if a picture were a tick. Counted in ticks, the 4 s raised tier (Daystar_esp, PATRIOT-Family_Entertainment on cow after two starvations) asks 119 ticks = 238 pictures of a 160-picture queue: the queue pins full and drops the oldest picture continuously (local, deep target, 5 min: 1202 pictures). A decimating source's targets are capped at 3/4 of the queue (the mosaic slot rule; capacity − 8 still dropped 219 — the queue swings ±16–20 pictures at 59.94): 120 pictures = 2.0 s at 59.94 → 29.97, 0 drops (deep target 111–132 pictures; normal target ~60 = 1 s). A source at the house rate keeps capacity − 8.
Not in this change: a start-up backlog longer than the 160-picture queue (2.67 s of a 59.94 source, with or without `-r`) still
sheds on non-master rungs — the cow-1 restart drops of 11-12 09:01 were that (set-up 3.3 s with seven channels restarting).

## 2.2.0 — release: 2.2.0-rc5 unchanged, version only

**Same code as 2.2.0-rc5** (adaptive-2.2 87cdf65cc5); only `PTVENCODER_VERSION` changes. What makes it the release:
- **Overnight soak of rc5** (2026-11-11 20:20 → 11-12 07:33 CET) on the new soak tier live-transcoder (8) +
  tmtg-cow-transcoder-1 (64) + tmtg-cow-transcoder-2 (29) = 101 channels, with the same channels on cor-1/2 (2.0.2-pre4) as
  the control: 0 restarts, 0 cores, RSS max +3.4 MB/h (median 0.1), SCTE-35 in = out on every single-input channel, large
  source time jumps handled (TruBLU step backs to −2698 s, Weather_nation +9047 s forward); mosaic lip sync flat
  (RAV mosaic cell measured on air: rc5 +3 ms, pre4 on cor-2 wanders ±120 ms).
- **rc5 gate** (vs rc4, kit 5d72d5b, media-v11): 267 runs, 0 regressions, 0 INVALID; T-453 forward key `vt-t453f`
  rc4 FAIL / rc5 PASS; smoke 35/1/0 with the one mosaic cross-slot blip re-run 3/3 PASS.
- rc4 canary (live-transcoder + cor-3, 2026-11-10/11) fixed T-453's step-back case on air (GYF SCTE-35 back).

## 2.2.0-rc5 — 2.2.0-rc4 + SCTE-35 survives a large forward jump; a cue can no longer block the cue stream (T-453)

**SCTE-35 keeps flowing after the source returns far ahead in time (T-453).** cor-3, 2026-11-10 19:23 / 19:34 CST (rc4):
FaithNFreedom_TV and Biohackingville_TV came back from a ~170 s outage with their clock ~46000 s ahead; the timeline erased
the jump correctly, but from then on the output carried no SCTE-35 (the rc3 Growing_Your_Faith failure, mirrored). A cue of
the NEW content, 0.7 s ahead of its picture and read just before the jump's window opened, kept the old offset: its time lay
before the new content's start, so it was taken for old content — although the old content had ended 45820 s earlier. It
waited for a picture that never came, every later cue waited behind it, and after the queue filled they went out chained
behind its label. Now:
- a copy (cue, subtitle) whose time lies past the old content's end and within 10 s before the new content's start is new
  content and moves with the jump;
- backstop: a SCTE-35 cue labelled more than 10 s past the newest video read (a cue's time is the PCR it was read at, never
  ahead of the video) takes the video read's time and waits on it (`[PTV-VMAP] a SCTE-35 cue labelled ... relabelled`); a cue
  not shown within 60 s goes out with the video's offset (the T-335 path). A mislabelled cue costs at most that cue's timing,
  never every later cue until a restart.
Local repros (GYF source capture): forward jump +45821 / +46243 s after a 177 s outage — rc4 0 cues after the jump, rc5 all
1305 (the backstop alone also carries all 1305); the rc3 step back -41479 s — all 1305.

## 2.2.0-rc4 — 2.2.0-rc3 + SCTE-35 survives a large erased step back (T-453)

**SCTE-35 keeps flowing after the source jumps far back in time (T-453).** cor-3, 2026-11-09 09:06 CST (rc3): the source of
Growing_Your_Faith stepped its clock back 41523 s; the timeline erased the step correctly, but from then on the output carried
no SCTE-35 at all (0 packets on the cue PID) and the process grew ~25-30 MB/h — every cue was held in the muxers' interleave
buffers. One cue of the OLD content, read 33 ms before the step's window opened, was moved onto the new timeline by the
step's offset (the rule that a section read within two video pictures of a step belongs to the new content — right for the
-120 ms step it was made for, wrong when the overlap is the whole old timeline). It then waited for a picture that never
came, every later cue waited behind it, and after the queue filled they went out chained behind a label 41479 s ahead. Now a
cue read in that lag counts as new content only when its time lies within 10 s of the new content's start.
Kit (new key vt-t453 clean on cap-gyfstep, media-v13: a GYF source capture with the step re-created): rc3 FAIL — SCTE-35
stops at the step; rc4 PASS — 3.7 cues/s to the end.

## 2.2.0-rc3 — 2.2.0-rc2 + a source clock excursion nets to zero (T-451)

**A source whose clock steps away and comes back keeps its sync (T-451).** cor-3, 2026-11-07 02:50 (rc2): the source of
Curiosity_University and of MV_2x2_Curiosity_Channels slot 1 stepped its clock back 14768 s and returned 2 s later (the same
source did it on 11-06 03:40 too). The audio crossed first while the video went on on its old path; 300 ms past the crossing
point the video was taken as "did not cross", so the departure went out as two single-stream steps ("labels as sent") and the
joint return was erased — the output ended 4 h off: the single's A/V 126 s apart, the slot re-locked +14766 s without sound,
both restarted by sync_check. On 11-06 the return had split too and the two halves happened to cancel. Now:
- a step the input's silence does not explain (a step back beyond 2 s, or a forward step beyond the stream's own silence by
  more than 2 s) waits up to the full window (3 s) for its partners instead of judging a partner that goes on on its old path
  as "did not cross" after 300 ms (the video's pictures keep flowing meanwhile). A plain hole closes as before, and a partner
  already more than 2 s past the crossing point did not cross (a video nulled 20 s while its audio flowed);
- the audio partner of a program event must have crossed by the video's amount (an audio's return leg arriving in the window
  of the video's departure made one "step back erased" of two opposite steps);
- a program event takes its damage phase with it, and the phase ends at its last corrupt packet, not at the window's close
  (a return 2 s after a damaged departure kept 2.12 s of content that was all there as a hole; live 1.88 s).
Kit (new scenario sync_excursion; keys vt / vt-ar01 / vt-mirror sync_excursion + mv04-t451): rc2 FAIL on every shape (audio
dead for the rest of the run / dark 8.85 s / slot 0 dark 110 s), rc3 PASS with the excursion netting to ±0.04 s. The T-431 /
T-433 scenarios (jumpback, restartlate) are gate keys now too. Full gate vs rc1: 0 regressions (the first two rc3 builds held a
plain 10 s gap and a 20 s video-only null 3 s for a partner — caught by the gate, fixed before release). One deliberate change:
a video-only forward relabel with no wall silence (gate fwd_pts_jump) now waits ~1.9 s for a partner (rc2 0.2 s) — in its
first second it is indistinguishable from an excursion whose audio leads.

## 2.2.0-rc2 — 2.2.0-rc1 + a mosaic slot back from an outage longer than its input timeout keeps the hole (T-449)

**A mosaic slot drops the PES tails a read timeout flushes (T-449).** cor-3 MV_2x2_Curiosity_Channels, 2026-11-06 (pre12):
two slot sources were dark 19 h 12 m. At the slot input timeout (30 min) the failed read made mpegts hand back its pending
PES; the slot took that tail as its last arrival, so on the return the hole was measured from the timeout and the timeline
erased 1801 s of it as flow — the slot re-locked +1801 s, its delay ran away and its sound never came back until sync_check
restarted the mosaic (DEAD_AUDIO_TRACK). The 2.0.0-pre5 rule that drops these tails was single-input only; it now covers
every reopening input, and a mosaic slot logs `[PTV-REOPEN] input '…' read failed (…) — N flushed PES tails dropped`.
Kit (new key mv04-t449/sync_gap_40: a 40 s slot outage with a 10 s slot timeout): rc1 FAIL 2/2 (9.8 s erased, slot sound
dark 8.8 s, the other slots' sound 0.4 s gaps) → PASS 3/3, hole kept. Mosaic gate keys (kit 5d72d5b, media-v11): 39/39 PASS,
0 regressions vs the rc baseline.

## 2.2.0-rc1 — the 2.2.0 release candidate: 2.2.0-pre12 unchanged, version only

**Same code as 2.2.0-pre12** (adaptive-2.2 5fc94ca504); only `PTVENCODER_VERSION` changes. What makes it the candidate:
- **24 h canary soak of pre12** (live-transcoder + tmtg-cor-transcoder-3, 47 channels, 2026-11-05 07:46 → 11-06 07:46):
  0 cores, 0 restart loops; single-input lip sync within ±20 ms all day; regulation as designed (WB Port / WB Int / JLTV /
  In Trouble regulated, Heartland / Retro / Revn / Sportz switched once and stayed, TruBLU 01:45 → 01:55 switched and
  regulated again = T-444 live).
- **Gate on the frozen 2.2.0-rc kit** (kit28 681e5a4, tag `kit-2.2.0-rc`, media-v11): 265 keys, 260 PASS, 0 INVALID; the
  5 FAILs are the 2 SCTE-35 "KNOWN lead-outage only" keys + 3 keys that fail identically on every binary (pre11 too).
- **T-071 fleet parity** (`-bind_report` vs the wrapper): 286 programs identical, 6 differences all intended / fixed /
  owner-accepted, 39 offline (autostart=false or dead source).

## 2.2.0-pre12 — 2.2.0-pre11 + a wandering PCR stays regulated, the no-clock switch is reversible, steps keep subtitles on their picture (T-443, T-444, T-332)

**A PCR that wanders against its arrivals is still a clock (T-443).** On cor-3 Western_Bound_Portugues switched to
pass-through ~9 min after start ("its PCR runs ahead of the arrivals"). Measured on 3 h read-only captures of WB Int /
Port: the packets arrive at real time (arrival − video PTS within ±0.1 s), but the PCR wanders up to ±1 s against them,
in steps of −1.4…−9.8 ms (the log's "PCR jump −0.0 s") and +1.06 / +1.17 s. pre11 took each step as a jump and, the last
scheduled time having passed, as an outage: it re-anchored at that packet + D, the next packets waited up to 2.3 s,
rising — the false "runs ahead" rule. Now a step back of less than 0.1 s is jitter (the schedule goes on), and a jump
re-anchors at arrival + D only after a real outage (arrivals stopped for 1 s or more, or a reopen); otherwise the
schedule goes on and the drift servo follows. Replays: WB Int pre11 3 / 3 switched, 12-18 repeats, +0.4-0.6 s → 0 / 3,
0 repeats, +0; WB Port worst wait 1.46-1.51 s → 0.74-0.76 s.

**The no-clock switch is reversible (T-444, owner 2026-11-04: a glitch over a long run must not leave channels switched
for good).** pre11 switched on the first sign and stayed switched until a restart; on cor-3 a glitch did that to two
clock sources in a day (WB Port above; TruBLU: a third 1-2 s PCR gap inside source damage). While switched, the schedule
keeps running on the PCR in the background; either sign (a 1 s PCR gap with data flowing, a 2 s window whose earliest
packet would wait more than D + max(1 s, D / 2)) restarts a 10 min count. 10 min without a sign = regulated again: the
current packet is due now and the drift servo builds the hold up to D (about 40 s at D 0.5 s, no step). One line each way:
`[PTV-REG] inK … no clock to pace by: the input passes as it arrives (not regulated) until its PCR is a clock again for
10 min` / `[PTV-REG] inK its PCR has been a clock for 10 min — regulated again (the hold builds up to D 0.5 s over ~1 min)`;
the status line shows `unreg=N` while N inputs are switched. Detection stays fast (~6 s): a Lukentv source (Heartland)
keeps switching at once and never returns (its sign recurs every 4 s). Gate key `vt-regback` (a WB Port slice with 3 PCR
gaps, a 30 s test window): pre11 FAIL, pre12 PASS.

**A subtitle / cue muxed after a stepped picture takes the step (T-332).** After a backward source step the copied DVB
subtitles and SCTE-35 cues whose source time lies in the overlap with the old content are told apart by read order. lavf
hands the stepped picture out up to two video packets after its PES started, so a subtitle muxed right after it was read
first and kept the old offset: gate rich5994b `sync_bstep`, the third −120 ms step, the DVB subtitle and its cue 120 ms
early on every run. Now a copy read in that lag that lies after the stepped picture in the mux (or has no position: a
section) belongs to the new content. Same key: −120 ms → 0 ms.

**Full gate** (kit 542d30d, media-v10, 265 runs): 260 PASS, 0 regressions against pre11, the one fix above; the 5
non-PASS rows are the 2 SCTE-35 cues keeping their lead through an outage (by design) and 3 info keys failing on pre11 too.

## 2.2.0-pre11 — 2.2.0-pre10 + the regulator paces only by a PCR that is a clock (T-441)

**A PCR that is no clock is not paced by: the input passes as it arrives (as unregulated, as on pre9), said once:**
`[PTV-REG] inK its PCR runs ahead of the arrivals … / its PCR comes only every X s … — no clock to pace by: the input
passes as it arrives from now on (not regulated)`. What it held leaves at once.

- **It runs ahead of the arrivals.** One packager's sources (Lukentv: Heartland, Retro, Revn on cor-1 / cor-3) stamp
  each 4 s segment with 5.8 s of PCR and step back 1.8 s at the next; their PTS / DTS run exactly at real time (90 s
  read-only capture, `fixture-media/cap-heartland-t441`). Paced by that PCR, pre10 held 1.8 s more per segment: on cor-3
  Heartland's hold went 2.4 -> 73 s in 3 min, then the FIFO cap, 9905 of 14611 frames repeated. Rule: in three 2 s
  windows in a row the earliest packet waits more than D + max(1 s, D / 2), each longer than the last (the drift servo
  at its limit and losing). A hole or a jitter burst raises the wait once, then it falls. The Heartland replay switches
  ~7 s in: 11 repeats and 0.37 s of extra delay at the start, then lip sync +0 (pre9: 0 / 0; pre10: 832 repeats and the
  output 27.7 s behind at 89 s, growing).
- **It comes less than once a second.** Nothing But Sportz carries one PCR per 8.3 s segment (the spec: every 0.1 s);
  pre10 logged a false "hole 8.3 s" every 16 s. Rule: three times in 60 s the data flowed for more than 1 s with no PCR.
  A burst's PCR jump (Fintech's +2 s) comes with PCR packets close together and does not count; nor does an outage.

## 2.2.0-pre10 — 2.2.0-pre9 + every udp input regulated by default at 0.5 s, the schedule follows the source (T-439)

**Regulated by default (T-439, owner 2026-11-02: "default value should be very small, as we don't want it to add too
much delay").** No `-regulate` now means `-regulate 0.5s`; `-regulate 0` turns it off, `-regulate 8` (SV_REGULATE=8)
stays for the bursty channels. 0.5 s covers the arrival jitter of every non-bursty production source measured over
30 min (test-results/t439: clean sources <= 0.13 s, the glo-3 origins and WildTV 0.25-0.40 s for 99.9 % of packets,
worst 0.50 s). A packet later than D passes as it comes, as it would unregulated, and the minute it happens in says
so: `[PTV-REG] inK N of M PCR packets later than D in the last 60s (worst X s past due)` — a channel that prints it
every minute (SYRIA_TV: ~1.1 s of chunky delivery) wants a larger D.

**The schedule follows the source's delivery.** It was anchored at the first packet and never corrected: the glo-3
origins' arrival wanders up to 1 s against their PCR over minutes, and the hold kept all of it as delay (TOLLY after
a PCR glitch: 0.5 -> 4.9 s in 30 min); a source running the other way emptied it and regulation silently stopped. Now
the earliest packet of each 10 s waits exactly D: the schedule runs -(its wait - D) / 30 s faster or slower, at most
2 %. Measured on the built code (same binary, the servo off via the test-only `PTV_TEST_REG_NOSERVO`): a source
0.5 % fast held 0.60 -> 2.01 s without, 0.59 -> 0.65 s with; 0.5 % slow drained to -0.94 s (every packet late)
without, 0.35 s and none late with. It also takes the start's luck out of the hold: the first packet no longer
decides it. With `-regulate 8` the earliest packet waits 8 s and a gap up to 8 s is covered, as before.

**The FIFO grows as it fills** (from 2048 datagrams to the D + 10 s cap): a 0.5 s hold costs ~2.7 MB per input,
not ~26 MB.

**A mosaic slot drops the pre-gap tail picture by its dry spell, not a fixed 1 s.** After a hole, the slot's last pre-gap
PES completes with post-gap bytes and decodes as a stale picture (T-350). The tail rule dropped it only when it was more
than 1 s late. A tail is late by the dry spell less a picture. A 2.000 s hole played on its PCR (regulated by default)
put it at 1.000 or 1.040 s, depending on the tick phase, and at 1.000 s it was shown. That stale picture re-armed the
slot's sound bound (T-411): the returning sound parked ~0.7 s, the slot's audio PID went dark, and the mux held the whole
mosaic for 0.9-1.0 s (gate key `mv04/sync_flapping`, 6 of 18 runs). pre9 always put it at 1.040 s, because its input saw
the 2.08 s wire gap: 0 of 18. A tail late by more than half the dry spell is now dropped. Same key: 18 of 18 PASS,
worst output stall 182-229 ms (pre9 141-268 ms).

**The regulator follows a PCR that moves PID.** It locked onto the first PID carrying a PCR. When a provider moves the
PCR with its video (the gate's `sync_vpidmove_30`: 0x100 -> 0x1e1 at 30 s), no PCR came on the locked PID, the
schedule stopped, and the input ran unregulated from the move on. The gate key failed with 3 flashes without their
beep (38.4-40.6 s), reproducibly. Now, once the locked PID has carried no PCR for 1 s, a PID that carries one takes
over, logged as `[PTV-REG] inK PCR moved: pid A -> B`. Its first PCR continues the schedule on the same clock.
Measured: the schedule continues at 0.50 s across the move, and the key passes 3 of 3.

## 2.2.0-pre9 — 2.2.0-pre8 + lip-sync reading after a video gap, mosaic start-up, burst reports everywhere, regulator holes (T-428, T-435, T-436, T-437, T-438)

**The single-input `lipsync=` reading ignores a held picture (T-428).** A short video-only gap repeats the last picture,
and the reading's 30 s video average took every repeat in: after a 3 s gap it read +105…+144 ms, decaying over minutes,
while the content was in sync (ruler 0.0 ms). It now applies the mosaic's rule: a picture held for 0.5 s or more stops
feeding the reading, which re-seeds 1 s after pictures move again. The same scenario reads +0 ms at every status line.
On a live Stingray capture with 5 s holes, replayed at its recorded arrival times, pre8 read +229…+439 ms after the
holes; pre9 reads +0…+2 ms. Full gate (kit e45fecd, media-v7): 251 runs, 241 PASS, 0 regressions against pre7.

**A mosaic no longer starts its slots seconds deep after a slow set-up (T-435).** Nothing reads the slots between the
mosaic start and the running pipeline. On cor-3 the CUDA device took 5.2 s and the six NVENC opens about 3.2 s. In those
~8.7 s the ~5 s udp fifos of the Curiosity 2x2 overran, and each slot began on stale content followed by a 4–5 s hole.
The hole then became the slot's depth: a freeze of its length, every later picture that much deep, and a 4.3 s re-lock
on air at 76 s. The slots' decoded queues also held about 0.9 GB more memory (2.3 GB against 1.4 GB). The CUDA device is
now created on its own thread before the inputs open (`-init_hw_device cuda…`). The mosaic start waits for it while live
slots keep reading and dropping, so only the ~3.5 s output set-up stays unread. Local repro with cor-3's timing scaled to
the fifo: overrun lines 2246 → 8, the −6.3 s start-up hole gone, slot queue 54 → 26 pictures, RSS 270 → 205 MB (the
no-delay baseline is 193–211 MB). A single input takes the device at the old point and only gains the overlap. The log
line now reads `CUDA device N (… created in X s while the inputs opened)`.

**A regulated input reports its bursts (T-436).** With `-regulate` the demuxer reads an already-paced stream, so
`[PTV-BURSTY]` went quiet on exactly the channels that burst. The regulator now measures arrivals at the socket and
prints, per minute with a stall: `[PTV-BURSTY] inK N stalls >=1.5s in the last 60s (worst X s) at the input — regulated:
A-B s held (D d s)`. A low end near 0 means D barely covers the gaps.

**A mosaic slot reports its bursts (T-438).** Each slot's demuxer measured its arrival stalls, but the per-minute line was
printed only for a single live input, so an unregulated mosaic gave no burst report at all. A slot now prints
`[PTV-BURSTY] inK N stalls >=1.5s in the last 60s (worst X s) — mosaic slot`. The single-input tip to set `PTV_PREROLL_MS`,
which a slot with 3 or more stalls in a minute used to print, is no longer printed for mosaic slots. Kit mv25 with slot 0
delivered in 6 s bursts: one slot line (`in0 11 stalls … worst 6.0s`) instead of the single-input tip; a clean mosaic
prints no burst line. With T-436 every input now reports its bursts: single, mosaic slot, regulated or not.

**The regulator keeps a real-time hole on its schedule (T-437).** An origin that skips a segment stops sending for ~5 s
and resumes with a PCR jump of the same length (glo-3 SOFAST). The regulator took every PCR step for a restart or a loop
and continued its schedule, which ate the hold at each hole and ran it dry at every second one. A forward jump that
comes with an arrival stop of the same length now keeps the PCR schedule, logged `[PTV-REG] inK hole X s … kept on its
schedule`. On the live Stingray replay, the hold after each hole is now 8.1–8.2 s; before it was 3.0 / 8.0 / 2.4 / 8.0 s,
dropping to −2.2 s.

Test-only hooks: `PTV_TEST_MV_SETUP_S` (sleep after the mosaic start, nobody reading) and `PTV_TEST_HWDEV_S` (the CUDA
device creation takes N s more).

## 2.2.0-pre8 — 2.2.0-pre7 + a regulated mosaic waits for its slots (T-434)

**Mosaics with `-regulate D`: the `-slot_wait` clock starts D later (T-434).** The regulator holds every input back by D,
so no slot can go live before D + its probe (~9 s at D = 8). Until pre7 the 3 s `-slot_wait` had always expired by then,
and the mosaic started the moment the first slots went live. A slot that went live a moment later was starved for 4–8
ticks at the start, then ran 160–320 ms deep; a minute in, the T-422 rule shed one tick per 10 s, so that slot's pictures
drifted against its sound on air. Now the wait is `-slot_wait` + D (`[PTV-OUT] slot_wait 11 s expired` names the
total when a slot is missing). Mosaics without `-regulate`, and single-input channels, are unchanged.

Measured on the kit (25 fps RAV mosaic, `-regulate 8`, `sync_gap_20`, kit28 0b408b9): pre6 / pre7 — the mosaic starts with 3 of
4 slots live, the late slot has 8 startup holds, then its offset runs to −120…−200 ms, CROSS-SLOT FAIL; the same runs
with `-slot_wait 12` — 4 / 4 slots live at the start, 0 holds, 0 offset change, PASS.

## 2.2.0-pre7 — 2.2.0-pre6 + a mosaic slot not live at the start keeps its CC track (T-072, D37)

**Mosaics with `-cc_slots`: every configured slot's CC→teletext track is in the output from the start (T-072).** The output
track set is fixed at the start (spec §19, D37): until pre6 a slot whose source was not there at the start got no CC track
at all — when it joined later, its captions were never carried (the PMT cannot gain a track mid-run). Now its track (page
888 + slot, PID 7000 + slot) is declared from the start, empty until the slot joins, and carries its captions from the
join on. A slot that never joins keeps an empty, declared track. Without `cc_lang` the track's character set follows the
slot's source, read when it joins (its first audio language; `eng` otherwise), as a live slot's does at the start.

Measured on the kit (29.97 RAV mosaic, CC on all four slots, slot 2 late): joins at 40 s — pre6 no page 890, pre7 page 890
from the join, 27 / 27 captions, offset 0; never joins — PID 0x1b5a declared, empty, no errors; a Spanish late slot —
`[PTV-CC] in2 joined: source language "spa" -> G0 subset 5`, national subset 5 on the wire from the join (slot 1: 0).
The wrapper keeps a down slot's CC track from this version on (`SV_CC_EXTRACT=true`; transcoder `t072-dead-slot-cc`).

## 2.2.0-pre6 — 2.2.0-pre5 + a source restart that starts with its audio is one event (T-433); a late mosaic slot keeps the other slots' caption labels (T-432)

**Always on (single input and every mosaic slot): a silent video is the partner of a window its audio opens (T-433).**
cor-3 Azorse_TV 2026-10-31 07:00 CDT (2.2.0-pre5; pre3 the same on the same pattern): the source died in a trickle — its
video stopped ~3 s before its audio — and restarted on a clock 43210 s back with the audio 1 s first. The audio's window did
not wait for the video (it had not flowed just before the silence) and closed at once; a stale old picture arriving in the
window also counted as "the video goes on", and wiped the video's own wall evidence. Result: two single-stream steps with
their labels as sent, the output audio dead until sync_check restarted the channel 6 min later. Now the video, which decides
a program event, is waited for (up to 3 s), a stale old picture does not end that wait, and the gap is measured from the
video's last real picture. Measured on the kit's `sync_restartlate` (Azorse's shape): pre3 / pre5 → audio PID dark 101 s,
never live; pre6 → one event "new domain, gap kept" (8.08 s), lip sync 2.2 ms, live 0.8 s after the source is clean.

**Mosaics with `-cc_slots`: a slot not live at the start no longer shifts the other slots' caption labels (T-432).** Such a
slot gets no CC track (spec §9, until the PMT update, T-072), and every later slot's track took the previous slot's
`-metadata:s:s:N` label (TruBlue 2×2 replay: slot 2's captions labelled `mvb`). Each slot now keeps its requested index;
copied subtitles start after all of them. Fleet logs: latent (no late start dropped a CC track in 2 weeks).

## 2.2.0-pre5 — 2.2.0-pre4 + a timestamp jump that comes back while the audio is silent stays one event (T-431)

**Always on (single input and every mosaic slot): the timeline waits for a silent partner.** When a source's timestamps
jump, ptvencoder holds the input for up to 1 s to see which streams jumped together and moves them as one. Until pre4 that
second ran from the moment the window opened, so a stream that was flowing but sent nothing in it (an audio PID silent
for a moment around a damaged return) counted as "did not jump": the video went out as a single-stream step with its labels
as sent, the audio followed later as its own. live-transcoder Fashion 2026-10-30 (2.2.0-pre3): a corrupt +10313 s jump,
erased correctly; 45 s later the return (−10312.9 s) with the audio silent 1.26 s → house_skew +4785 s, ~2.5 min of bad
picture, sync_check restart. Now the second runs from the silent partner's first packet (up to 3 s in all), and a partner
silent for all 3 s no longer counts as flowing (the video's step is then applied to every stream; the audio joins it on
its next packet).

Measured on the kit's `sync_jumpback` (Fashion's shape): pre4 → hs +146 s, audio dark 74 s; pre5 → one event, hs 0, lip
sync +2…+16 ms. Audio silent 2.5 s: was the same failure, now passes; 4 / 8 s: one event, lip sync 0.0 ms after the gap,
+1.7 s latency kept (the 3 s wait). No silence: unchanged.

## 2.2.0-pre4 — 2.2.0-pre3 + `-ladder` for Metropolitan: explicit rung sizes, mosaics, audio bitrate per rung; mosaic cells keep the pixel shape

Everything here is reached only through `-ladder` (the wrapper hands Metropolitan's `SV_LADDER` over as `-ladder` from this
version, transcoder branch t066-ladder). A command without `-ladder` runs exactly as in pre3, and an `autox<H>` ladder
expands to the same graph and options as pre3 (argv and graph diffed: identical).

**Opt-in (`-ladder`):**
- **Explicit rung sizes `LABEL:WxH:VBITRATE[:ABITRATE]@IP:PORT` (T-066).** Each rung is exactly W×H (both even). The
  picture is fitted by its display aspect, pixel shape included: the same shape within 1 % is a plain scale (16:9 HD and
  16:9 anamorphic SD on 16:9 rungs), any other shape is fitted whole with black bars (a 4:3 source on 854×480 → a 640×480
  picture at x=106). CUDA: scale_cuda + pad_cuda; CPU: scale + pad. `autox<H>` keeps the source-shaped width as before.
- **Mosaics through `-ladder`** (2 or 4 inputs): the wrapper's grid (per-cell CPU bwdif, fit, pad; side by side or 2×2) at
  the first rung's size, then one scaler per rung; `-gap <px>` = the wrapper's SV_GAP (built with pad instead of a colour
  source + overlays). The 1080p rung's frames are byte-identical to the wrapper's graph for 2 and 4 inputs, gap 0 / 6 / 8.
  `-deint film` is refused for a mosaic.
- **Audio bitrate per rung and per track.** `-b:a[:N] tier` in the template takes, per rung: the rung's `:ABITRATE`, else
  `-b:a:lo` when the rung is at or below `-lo_at`, else the new `-b:a:hi`; a missing `-b:a:hi` is an error. A track with
  a fixed `-b:a:N` (the 5.1 track) keeps it on every rung.

**Always on (mosaics, T-430): a cell is fitted by the picture's display shape.** Until pre3 a mosaic cell used the pixel
count, not the pixel shape: a 16:9 SD slot stored as 720×576 with wide pixels was drawn squeezed, as if it were 5:4. The
cell scaler now uses the pixel shape (`-ladder`'s mosaic here, the wrapper's graph from transcoder t066-ladder on this
version), and the compositor keeps each slot's pixel shape at the one its graph was built with — a black slate, or a
source that flips 4:3 / 16:9, no longer re-fits the cell mid-run. Square-pixel slots (all 25 fleet mosaic sources,
checked 2026-10-29) come out unchanged.

**Correction to the 2.2.0-pre3 notes (`-deint film`):** a longer re-sample (2026-10-29) found Racer_TV 81 % camera video and
2 % 3:2 (the 35 s sample caught one promo), Sportsman 0 %, World_Fishing 1 %; Euronews has 3:2, but film mode was not
visibly better on its real frames (one sharper, one blurrier). No channel is set to `-deint film`; it stays opt-in.

## 2.2.0-pre3 — 2.2.0-pre2 + every carried SCTE-35 declared by default, -deint film

**Always on:**
- **Every SCTE-35 the output carries is declared, whichever map brought it (T-429, D37).** With the default `-map 0:d?`
  a source that has SCTE-35 at the start keeps its SCTE-35 PID through an outage that comes back without it — empty
  until the source sends it again, then carried on the same PID — instead of exit 4 and a re-probe (cor-3 Fintech_247,
  ~1/day; fixture: pre2 exit 4 at 40 s, now runs on and carries the returning cues). No per-channel setting; a source
  without SCTE-35 at the start gets no SCTE-35 PID, as before. Limit as in pre2: only a SCTE-35 at the END of the
  source's stream list may be missing after a reopen. An empty SCTE-35 PID does not slow the sync_check output probe
  (A/B 5.8 s / 5.8 s).
- **A SCTE-35 that appears only after the start is logged by name.** `[PTV-SRC] in0 SCTE-35 appeared on pid 0x… after the
  start — NOT on the output (no SCTE-35 at the start; SV_SCTE35=declared carries it), cues lost until a restart` (was the
  generic "stream appeared after open — ignored"). Behaviour unchanged; the fleet sweep counts it.

**Opt-in:**
- **`-deint film` on the `-ladder` graph (T-421).** Inverse telecine (`fieldmatch`) in front of bwdif: hard-telecined
  film (3:2 on 29.97i, 2:2 on 25i) is woven back into whole pictures; whatever is still combed (camera video, a video
  ticker) is deinterlaced by bwdif as before. No decimate — the output rate is unchanged. Fixtures: 3:2 film 34.5 → 56.6
  dB PSNR against the film master through ptvencoder; camera 50i identical. Real sources with hard 3:2 (2026-10-28
  survey): Euronews (cor-3), Racer_TV (cor-2); bursts on Sportsman, World_Fishing. Cost: 7.1 ms per 1080i frame on one
  CPU core. `-deint auto` stays the default.

## 2.2.0-pre2 — 2.2.0-pre1 + a stream born after the open is adopted in-process: declared SCTE-35 (T-429) and a moved video (T-428)

**Opt-in:**
- **Declared SCTE-35 `-map K:d:scte35` (T-429, spec §8.2 / D37).** The output PID exists from the start even when the
  source's PMT has no SCTE-35 yet; the first SCTE-35 stream that appears is carried on it (`[PTV-SRC] in0 SCTE-35 appeared
  on pid 0x… — carried on the declared output PID`). Was: a PID born after the open was ignored for the run — every cue
  lost until a restart (fixture: SCTE-35 20 s late → 0 cues; now 15–16). A reopen that comes back without the
  declared SCTE-35 keeps running with the PID empty until the source sends it again (Fintech_247's layout: pre1 exit 4 at
  37 s; now runs on). Limit: only a declared stream at the END of the source's stream list may be missing after a reopen.

**Always on:**
- **A video moved to a new PID is taken over in-process (T-428).** The late-born video stream that delivers while the
  bound one is silent ≥ 2 s gets a decoder ahead of its next packet; the picture resumes at its next keyframe — no reopen,
  so nothing already played is read again (kit sync_vpidmove_30: 3/3 clean, was 2/3 with flashes without their beep after
  the reopen). `[PTV-SRC] input '…': video moved to pid 0x… — taken over in-process`. No spare slot left: the reopen, as
  before. (Each input keeps 4 spare per-stream slots for streams born later.)

## 2.2.0-pre1 — 2.1.0-pre7 + input regulator, audio rules + re-binding, -bind_report, -ladder, rung IDR alignment, in-track source changes

The first 2.2 pre-release (owner 2026-10-26: everything built so far; for the sandbox servers after the owner's trip).
Every new option is opt-in; the always-on changes are listed with their measurements.

**Always on:**
- **Every rung's IDR on the same pictures (T-426, spec D40).** Each rung encoder counted its GOP from its own first frame:
  on cor-3 NTD (2.1.0-pre7) the 480p rung's IDRs sat 2 frames after the 720p one for the whole run, so the renditions'
  ABR segments never lined up. The GOP now belongs to the output timeline: a frame on a GOP multiple is forced to an IDR on
  every rung (forced-idr). `[PTV-OUT] GOP N ticks on the output timeline`. PTV_NO_GOP_ALIGN=1 reverts.
- **Mosaic -slot_wait 3 s (T-425, D39; was 120 s).** A dead slot shows bars after 3 s instead of the mosaic dark for 2 min.
- **A video or audio codec change on the same PID swaps the decoder (T-428).** A PMT update H.264 ↔ HEVC (or mp2 → AAC)
  fed the old decoder the new codec: the picture frozen / the track silent for as long as it lasted, nothing logged
  (fixtures: 25 s frozen, 29 s silent). Now the decoder is swapped ahead of the new codec's first packet: `[PTV-SRC] in0
  video codec h264 → hevc on pid 0x100 — decoder swapped`.
- **A single input whose streams were only renumbered resumes (T-428, spec E9).** A reopen that finds the same layout
  on new PIDs (the video moved to a new PID) resumes like an outage instead of exit 4 (kit sync_vpidmove_30: frozen 3 s,
  then live; was exit 4).

**Opt-in:**
- **Input regulator `-regulate D` (T-423, D38).** Every udp:// input read at its PCR time + D (8 s for ~6 s segments):
  burst-and-gap delivery (HLS over SRT) reaches the encoder as a real-time stream. Fintech bursts 0 ms / 3 repeats
  (direct +6.8 s / 411); Unique_TV 3 h 0 silences / 0 repeats (plain 1 / 13). A PCR-less input passes through (warned).
- **Audio rules on -map (T-427, spec §7):** `a:main`, `a:langs`, `a:lang=xxx`, `a:multich`, `a:pid=`, `a:index=` with
  `,c= ,b= ,ac= ,af= ,lang= ,label= ,title= ,default=1`; `-audio_lang_override`, `-audio_codec_pref`, `-audio_dedup`,
  `-audio_dedup_chan_strict`. A rule's track follows its source inside its language + role (D36): the 5.1 gone from the
  PMT → the mp2 of the same language after 167 ms (was 20 s of silence until it returned), back when it returns.
- **`-bind_report <dur>` (T-071):** a dry run printing every output stream with its PID and source. 9 real channels: the
  wrapper's command and its rule command give the same wire (1 intended improvement: Euronews AC-3 over mp2).
- **`-ladder` (spec §16, step 4a):** the ladder as data (`LABEL:autoxH:VBITRATE@IP:PORT`, `-max_res`, `-deint`,
  `-timestamp_overlay`, `-lo_at`, `-b:a:lo`); expands to exactly the wrapper's graph and rung options (Cinestar: identical).

## 2.1.0-pre7 — 2.1.0-pre6 + a mosaic slot follows clock drift one picture at a time (T-422), a source that returns incomplete is retried, not restarted (T-424)

The last 2.1 pre-release (owner 2026-10-24: 2.1 closes after pre7; binder / ladder → 2.2).

- **A mosaic slot follows a source clock that differs from the house one picture at a time (T-422).** A source faster than
  the house was followed by the unused-latency rule: once 60 s never went below the primed depth + 2 ticks it cut the whole
  excess in one step and then waited 60 s of fresh evidence — cor-3 RAV slot 0 (~140 ppm fast) cut −83…−116 ms of picture
  and sound every 10–15 min on pre5. Now, as a frame sync: one picture dropped per 10 s window, the history kept (the mirror
  of the slow-clock rule, which already repeats one picture at a time); one cut only past twice the primed depth (a backlog,
  not a clock). A slot 1000 ppm fast: pre6 7 cuts of 100–167 ms in 12 min → 16 one-picture steps (−33.4 ms), no re-lock; a
  ~3000 ppm slow slot (RAV slot 0 replay) followed as before (+1.0 s in 9 min, no repeats).
- **A single input that comes back incomplete is retried, not restarted (T-424).** A source that returns after a loss with
  fewer streams than at the start, the ones there as before (type, PID, language, video codec / size), is not complete yet:
  the reopen retries; still short after 10 s it is a real change (exit 4 for a re-probe, as before). cor-3 Fintech_247
  (~1/day): the provider's encoder restart came back with video + audio and its SCTE-35 PID a moment later — read as
  reshaped, the channel restarted for ~40 s dark and the re-probe found the same three streams. Log: `[PTV-SRC] in0 came
  back incomplete (N of M streams, the ones there as before) — retrying for up to 10 s before calling it reshaped`.

## 2.1.0-pre6 — 2.1.0-pre5 + the mosaic slot as a professional frame synchronizer: sound placed sample-accurately (T-420), one cut to the live edge (T-411), one rule per behaviour (T-422)

All changes are mosaic-only; single input is as in 2.1.0-pre5.

- **A mosaic slot's sound is placed sample-accurately (T-420).** The slot's sound goes through a short delay line: its place
  error is taken to the sample — silence written or samples dropped, with a 5 ms fade at the junction — instead of in whole
  codec frames, which left up to half a frame (10.7 ms at AAC 1024) for good after a re-lock: a 59.94 slot's sound +21..+25 ms
  after an outage (mv01 gap_20, by content: +24.7 → +5.1 ms). Empty in steady state. A slot's realized lag moves by at most a
  picture per sample: two source pictures labelled 29 pictures old (RAV slot 1) moved it 30 ms and left its sound −7.5 ms
  (now −1.6..+0.6 ms). Log: `[PTV-MV] aK sound re-placed ±N ms (lag step|drift; N so far)`, at most once in 10 s.
- **A decoder that falls behind cuts to the live edge (T-411).** A mosaic slot whose decoder banked more than 2 s drops the
  backlog to 1 s and resumes at the next keyframe; the compositor cuts the slot once, picture and sound at the same point —
  instead of decoding the backlog fast (pre5: 2–3 overflow steps in a slot's first minute after a mass restart). Sound that
  waits for its picture is capped at 6 s (was 30 s) and dropped past it, not played late. Log: `[PTV-MV] inK catch-up: the
  decoder had N packets banked (~ms) — dropped n, resuming at the next keyframe`, `[PTV-MV] aK sound more than 6 s ahead of
  its picture: dropped (N ms so far)`.
- **One rule per behaviour (T-422).** Removed the scenario-only rules: the overflow step's and the decoder catch-up's
  "first 60 s only" windows, the "this lateness is our own backlog" exception (T-414), and the start-up 5 s depth windows
  (one 10 s window / 60 s evidence everywhere). A mass restart is just a backlog. Restart repro: one cut per slot, 0 early
  bars, lip sync −4.9..+0.7 ms; bursts (kit 6 s / 20 s, rav-burst replay) no worse than pre5 (rav-burst bars 11 → 4).
- **A content hole is not clock drift (T-422).** A slot's slow-clock evidence restarted only after 0.5 s with no picture; a hole
  the buffer bridged never restarted it, and a source flapping 2 s off / 2 s on was read as a slow clock (+80 ms per
  minute; once a step landed on a flap, the slot ran dry and its held sound stalled the other slots' audio 130–160 ms). A jump
  of more than 0.5 s in a slot's content now restarts the 60 s of evidence. A really slow source (RAV slot 0, ~3000 ppm)
  is still followed (+1.0 s in 9 min, no repeats).
- TEST-ONLY: `PTV_TEST_MVTRACE=1` traces each slot's lags and each track's place error once a second.

## 2.1.0-pre5 — 2.1.0-pre4 + output frame-rate options (T-418), a decimated source shows the picture at the tick (T-413), a mosaic restart's catch-up without bars (T-411)

- **Output frame-rate options (T-418).** `-r` takes `source` (the source rate, as before), `auto` (the source rate snapped to
  the nearest standard rate within 2 %), an exact rate, `max:<rate>` (the source rate divided by the smallest integer that
  brings it to the rate or below: `max:30` = 59.94 -> 29.97, 60 -> 30, 50 -> 25, 25 / 29.97 unchanged) and `field` (an
  interlaced source at its field rate, 25i -> 50, with a field-rate deinterlacer in the chain — `bwdif mode=send_field`; without
  one, or on a progressive source, the source rate). One `[PTV-RATE]` line names the decision. The rate is chosen at start; a
  source that changes rate mid-run is converted to it. Field mode on film content (both fields from one film frame) moves a
  cut by up to a field, as plain ffmpeg does with the same chain (Cinestar: −19 ms) — it is meant for camera-interlaced channels.
- **A decimated source shows the picture at the tick (T-413).** A source faster than the output (59.94 -> 29.97) put every
  second picture on the half-tick line, and the picture shown each tick was the one half a tick early: every picture 16.7 ms
  late, the sound −15.8 ms by content. The decision line now sits half a source picture past the tick (the source period is
  learned from every picture, seeded from the probe): +0.7 ms, every shown picture the one at its tick. Sources at or below
  the output rate are stamped exactly as before.
- **A mosaic slot whose decoder catches up after the compose no longer shows bars (T-411).** After a mass restart a slot's
  decoder runs late, then delivers faster than real time: the slot queue (5.3 s) kept the newest pictures, the next one waited
  ahead of its time and the cell showed bars every ~5.3 s. Now (A) an overflowed slot steps to the newest content less the
  primed margin, picture and sound alike (a slot's first 60 s, at most once a second); (B) decoded sound more than 1 s past the
  shown picture + margin waits until the picture advances (lifted on a held / dead cell; normally empty, 30 s cap); (C) a slot
  whose own decoder holds > 1 s is not re-locked as a late source. Repro (compositor 6 s + one decoder 8 s late): 9 bars → 0.
  A fast catch-up may show 2–3 steps in a slot's first minute. pre6 replaces this with one cut to the live edge (T-411).
- TEST-ONLY `PTV_TEST_SRC_FPS=<rate>`: the probed source rate (a probe's odd reading).

## 2.1.0-pre4 — 2.1.0-pre3 + packet loss keeps lip sync (T-416), damage does not grow the latency (T-417), a mosaic restart under load keeps its memory and its picture (T-414)

- **Packet loss no longer leaves the picture one frame late for good (T-416).** libavcodec's best_effort_timestamp switches
  for the rest of the stream to the packet DTS once damage made the pts look faulty more often than the dts. Every picture
  after that was stamped 20 ms late on a 1080i25 source — one 40 ms tick after rounding, the sound unmoved: audio 40 ms
  early until the next restart, unseen by the lip-sync sensor. Found by a live 1 % loss test on Cinestar_Premiere (content
  A/V vs the source −3 → −43 ms), reproduced from its source capture in 2 of 5 loss patterns, the same on 2.0.2. A decoded
  picture now keeps its own pts (the guess only without one): all patterns hold −3.4 → −3.7 ms.
- **Damaged input no longer grows the cushion (T-417).** Pictures the decoder discards empty the frame queue while the
  source delivers; counted as starvations, two of them raised the single-input cushion 1 s → 4 s for 6 h and the house
  ran 0.6 % slow to fill it: +3 s of latency (live Cinestar 10 % loss). An empty queue with corrupt data within 5 s is
  not counted; a real delivery starvation still grows it.
- **A mosaic restart under load (T-414 + the 2.1.0-pre3 start-up bars).** At a mass restart the compositor started ~10 s
  after its slots went live: each slot banked to its 160-picture queue (5.3 s) and the decoders' buffer pools kept that
  high-water for the process life (cor-3 RAV 2x2 2416 MB vs 1027 MB on a box that composed in 2 s). The slot queue is
  now capped at twice the primed depth until the first compose: the replay of that start-up 2062 → 1004 MB. A slot's
  depth and margin are content time (the newest queued picture past the due line; the primed depth as a time): a
  decoder catching up after the compose read 'queue full' whatever was shed, and the 60 s rule shed the same 4.4 s again
  every minute (the slot 9.7 s ahead and starving); a 59.94 slot now gets the same ~1 s margin as the others (was 0.48 s).
  The start-up shed may repeat every 5 s window in the first 20 s (pre3: a 0.5 s first shed blocked the rest for a minute,
  the cell on bars every 5.3 s).
- TEST-ONLY `PTV_TEST_MV_PRESTALL_S=N`: the compositor starts N s late while the slot decoders bank.

## 2.1.0-pre3 — 2.1.0-pre2 + a mosaic slot follows a slow source clock without starving, and keeps its picture period (T-410 / T-411 follow-up)

- **A slow source clock no longer drains its mosaic slot (T-410 follow-up).** pre2's slow-clock rule added one tick of lag
  per 60 s, about 550 ppm at most. RAV slot 0 (59.94) runs 2400–3000 ppm slow for minutes at a time (its content against
  its arrival): the buffer emptied, the slot repeated pictures, ran late and re-locked +1 s every 7–13 min (1 s of silence
  each), lip sync −48…−61 ms in between. The rule now acts at half the primed depth in every 10 s window of a minute and
  adds one tick per window, two while the newest window is below a quarter: up to 6600 ppm. It keeps its history after a
  step (a shed or a re-lock still waits 60 s), and after a dry spell it waits 60 s. Replay of the captured RAV mosaic
  (20 min, arrival-timed, its production command): slot 0 repeats before the source's outage 0 (pre2 827), lip sync
  −1…−17 ms (pre2 −48…−61 ms), no re-lock; after the 18 s outage +7 repeats (pre2 +716).
- **A mosaic slot's picture period is its shortest step (T-411 follow-up).** pre2 learned the period as a 1/8 average of
  the picture steps; long steps (lost pictures, pictures a full queue dropped) raised it, and past 4x the period it
  ignored the real steps for good. cor-3 GB News slot 0 (40 ms) read 204 ms in its first 10 s after the mass restart:
  its depth and primed margin read 5x ('primed 5907 ms'), it shed −17.8 s, re-locked +17.1 s and showed bars, again every
  minute. The period is now the shortest step of each 2 s window with at least 8 steps — as the single-input period
  (T-011), a long step lengthens one step, never the period, and nothing carries over from one window to the next. A
  replayed 20 s backlog at 2.5x (one pop every few seconds, 4.6 s steps) keeps 40 ms, as pre2 does.

## 2.1.0-pre2 — 2.1.0-pre1 + mosaic slots keep their lag through jitter, holes and backlogs (T-410), no start-up / stall memory peak (T-412), even rate conversion (T-011, T-341), captions through corrupt pictures (T-326), source changes logged (T-003, T-400), retired paths deleted

- **A mosaic slot's lag no longer follows arrival jitter (T-410).** 2.1.0-pre1 re-locked on the buffer's AVERAGE depth: a
  jittery source (cor-3 Curiosity slot 1: depth 0.7–1.3 s every minute) re-locked ±100–300 ms every few minutes, each a
  visible step and a −16 ms lip-sync step. The lag now moves only on evidence that lasts: pictures late for 1 s at
  real-time pace (a delayed source) re-lock behind them; a start-up backlog the buffer never drains below is shed in one
  step; after the first 20 s, depth the buffer never used in 60 s is shed in one step, and a buffer that runs low in every
  10 s of a minute (a slower source clock) gets one tick more; after any step, 60 s of fresh evidence. Arrival jitter, a
  lone source hole and bursts move nothing. Replay of the real Curiosity slots with their arrival timing: slot 1 content
  A/V 0.0…+0.7 ms, 0 re-locks (2.1.0-pre1: −8…+8 ms, 6 re-locks; 2.0.2-pre8 0.0…+0.2 ms).
- **A backlog is skipped, not kept (T-412).** After this process or its decoding stalled (a mass restart: cor-3 RAV
  2425 MB on pre1 vs 1620 MB on 2.0.2-pre7, flat after the first 30 min), pre1 re-locked behind the first late picture
  and kept the backlog as latency (+1…2.5 s per slot) and as memory (every slot's queue full: 160 pictures). A backlog
  catches up faster than real time — each picture less late than the one before — and is now skipped, the lag unchanged
  (late = skip). There is no re-prime after an outage any more: the buffer refills by itself when the source comes back on
  time (it added the margin to the lag at every outage). 6 s stall test: peak 661 MB, lags back to 0 (pre1 1063 MB,
  2.0.2-pre8 665 MB).
- **What changed in the source is logged (T-003 step 1).** `[PTV-SRC] inK PMT version a → b (program P): N streams; added: …;
  gone: …` when the source's program changes, and `[PTV-SRC] inK audio track N (stream #S, pid …, lang) silent for 10 s while
  the video flows` / `… flowing again` for a mapped audio stream (sync_check restarts such a channel as DEAD_AUDIO_TRACK with
  nothing in our log to say why; a whole-source outage is not counted). Checked once a second; log only.
- **Captions survive a corrupt picture (T-326).** A video packet flagged corrupt is dropped before decode, and the EIA-608
  pair its SEI carried went with it ("oice" for "choice" on TruBLU, 32–47 corrupt packets an hour). The SEI leads the
  access unit and usually survives a damaged tail: its captions now go on as a caption-only packet and reach the tap in
  display order. Test (TruBLU 5-min capture, 785 non-reference pictures flagged corrupt): text 336 / 336 words identical to
  the undamaged source (without: 219, "generaons", "parentsave"). Log: `[PTV-CC] inK captions of a corrupt-discarded
  picture kept (N so far)`.
- **A source slower than the output rate converts evenly (T-011).** The output rate stays what the channel started with (the
  ladder's cadence, as a frame synchronizer keeps it); a slower source's pictures were shown as they arrived and decode
  delivers them bunched: 29.97 in a 59.94 house went 1-3-1-3 ticks a picture, 25 in 59.94 1…5 — judder until a restart
  (Greater Love TV, 59.94 → 29.97 mid-run, days of choppy output). A source at ≥ 1.5 ticks a picture is now shown by
  content time (the film-cadence path, its residence cap set by the cadence): measured 2-2-2 ticks for 29.97 in 59.94 and
  the exact 2/3 mix for 25 in 59.94. Residence does not move lip sync (house_skew excludes it). A rate change held 30 s is
  logged: `[PTV-SRC] in0 source frame rate changed 59.94 → 29.97 fps (house 59.94 fps: …)`.
  The source period is the shortest picture step of the last 2–4 s (lost pictures lengthen the average: 50 % loss on a
  25p source read 1.5 ticks, armed the path and left holes in the output timeline), and the path stands down while the
  input is damaged (corrupt data within 5 s), where the gap fill keeps the output linear.
- **A caption source that is not extracted says so (T-400).** Whether a channel makes teletext from CEA-608 is decided by
  the wrapper's start-up probe (`SV_CC_EXTRACT=auto`), which can miss captions under load (cor-3 RAV / RAV_Espanol at a
  mass restart ran without teletext). As in a professional encoder the caption output is per-channel configuration; the
  encoder's job is the alarm: `[PTV-CC] inK the source carries EIA-608 captions (A/53) but -cc_extract is not set for it`,
  once, after 10 real 608 pairs (A/53 with null padding only — sent by many encoders — is no carrier and stays silent).
  The fleet's logs then name the channels to pin to `SV_CC_EXTRACT=true` in the transcoder repo.
- **A mosaic slot faster than the mosaic decimates evenly (T-341).** A slot picture was due half a tick ahead of its tick;
  in a 59.94 slot of a 29.97 mosaic (the RAV 2x2) every second picture sits exactly on that line, and a 1/90000 s
  difference in its stamp (1501 or 1502) decided which tick it went to: 1-3-1-3 pictures a tick instead of 2, uneven
  motion. The picture nearest the tick is now shown: due half the slot's own period ahead when the slot is faster than the
  mosaic (half a tick otherwise, unchanged). MV-01 with alternating stamps: 2 pictures every tick, both neighbours 8.3 ms
  from the line (pre2 before the fix: 1 and 3 alternating for the whole run); lip sync unchanged.
- **The retired code paths are deleted (T-409 follow-up).** What 2.1.0-pre1 still compiled but never ran is gone: LAYERA
  (its buffer, flush, shared-flush pairing, audio anchor and wall-evidence split), the per-stream demux discontinuity
  absorber, the AGLUE step verdicts (`PTV_TL_AGLUE`), the mosaic slot PLL / anchor / open-loop follow, the mosaic residence
  pick, birth trim and REANCHOR2, and the `PTV_TIMELINE` switch with ~30 globals and their env switches: −4,500 lines.
  Default log and stats line unchanged; the `PTV_DIAG` mosaic `[PTV-AVSYNC]` line prints the measured offset and acomp only.
  Gate (251 keys, like for like with 2.1.0-pre1): 239 PASS, 0 regressions.
- Known open: a bursty (HLS-burst) mosaic slot's content-ahead re-lock never commits (T-411; no production mosaic has one).

## 2.1.0-pre1 — one decision per source event (T-409): the program timeline, the record door, mosaic frame synchronizers; RESYNC and RECANCHOR deleted

- **One classifier per input decides every timing event once, for all its streams.** A gap, a relabel, a restart, our own
  burst cut or a corrupt timestamp used to be detected and remedied independently in up to eight places (demux absorber,
  wall-evidence split, LAYERA, the door, AGLUE / ATRIM, RELABEL, house clock + corrector), each on one stream's labels;
  sync depended on the remedies cancelling (T-398, T-405, T-408). Now one window per event decides: hole kept, the flowing
  part erased (labels jumped further than the wall time), a relabel or step back erased, a restart as a new domain with
  its gap kept, corrupt labels dropped, or a single-stream step left as sent. The remedy is one program offset applied to
  every stream in whole pictures. Log: `[PTV-TL] event #N`. GYF 1 h production replay (38 burst cuts): content A/V
  −0.9…0.0 ms (2.0.2-pre8: walks to +30 ms).
- **Single input: the sound is placed where its picture was shown (the record door)** around events (within 30 s of a
  program event and while the source holds); the silence fill follows the picture on air. Fixes several holes inside one
  hold (sync_storm: 34 flashes without sound), burst cuts and flapping. `PTV_TL_NO_VMDOOR=1` = the house_skew placement (A/B).
- **Mosaic: every slot is a frame synchronizer.** Its picture is shown by content time at a lag: a lost picture repeats, a
  late one is skipped, rate conversion repeats / decimates — none of that moves the lag, so the slot's sound needs no step.
  The lag moves only by a re-lock (back from an outage with the primed margin, a start-up backlog, a buffer far off its
  depth; `[PTV-MV] inK re-locked`) or a whole-tick drift step, and the sound takes exactly the same step. The slot PLL
  (ACQUIRE / TRACK / FROZEN / backoff / bias), the count-paced residence, re-prime, birth trim and REANCHOR2 are not run.
  Measured first on cor-3 Curiosity: the PLL's steps were right but followed each damage step ~3.6 s late; content age
  of a slot 1.2 s (was 1.25–1.5 s). Stats line: `inK:sk=` is now the slot's realized lag, `pd=` / `sv=` count cadence /
  starvation repeats.
- **RESYNC and RECANCHOR are deleted** (owner 2026-10-21: escapes from dead zones the old remedies made; the corrector
  stays the slow safety net). Their env switches, the video IDR-skip executor and the `rsn=` stats token are gone. The
  timeline has no off switch. Retired but still compiled (deleted after the 2.1 canary soak): LAYERA, the demux absorber,
  the AGLUE verdicts (`PTV_TL_AGLUE=1` = on, A/B), the slot PLL.
- Known open: under 50 % packet loss one hole can be classified kept or part-erased by timing; the kept variant loses
  ~0.4 s of pictures right after a long stall return (gate vt-cin50-s2 loss_500, intermittent on the 2.1 dev builds).

## 2.0.2-pre8 — 2.0.2-pre7 + a source that switches picture size is scaled in-process (T-406), one timeline after a LAYERA outlier (T-405), wall absence counted once (T-408)

- **A source that switches its picture size keeps running (T-406).** glo-3's four Stingray channels exited ~2,300 times a day:
  their ingest flips between ABR renditions every 4–18 s and each new size ended the run (exit 4, re-probe, restart).
  A size that lasts (three consecutive pictures; a single odd picture stays the T-373 bit-flipped-SPS case) is now scaled to
  the graph's input size in-process, fit and centred on black (aspect kept within 1 %), and each size is logged once.
  Replay of the captured source: pre7 exits at the first switch, pre8 runs through every switch. `PTV_NO_VRESIZE=1` reverts.
- **One timeline after a corrupt-label verdict (T-405).** glo-2 AlrightTV (twice on 2026-10-21): the origin restarted both
  streams 120 s back, ~0.3 s of the old timeline intruded, then it restarted again 5 s back. The flush that judged the
  intrusion a corrupt outlier re-applied the previous event's +120 s, kept the video's intrusion and released the audio's
  −5 s step raw while the video was glued alone: sound 120 s (then 5 s) early until sync_check restarted the channel. An
  outlier flush now moves no labels, places every stream by the trigger's bases, and holds a stream that steps again so
  every stream crosses that step in one cycle. Replay through the channel's production command: pre7 video PTS hole
  +231 s, lip sync −5.16 s; pre8 lip sync 0/−1 ms, output linear. `PTV_NO_OLR_ZERO=1` reverts.
- **An outage's wall time is evidence once (T-408).** Nothing_But_Sportz (cor-3 + cor-1, 2026-10-20): after a 43.7 s
  outage the video's +54 s label step came in two packets, the PES-tail carry handed the first one's wall gap to the
  second and both were kept as a real hole (54 s for 43.7 s of wall), while the audio's one step was split and 10.1 s
  of it erased: sound 10.1 s early, steady. A split now spends its wall evidence. Fixture built from the channel's
  capture: pre7 lip sync +7.6 s, pre8 +0…+9 ms. `PTV_NO_WEV_SPEND=1` reverts.
- Upstream FFmpeg `adfe258a6a` merged (no conflict).

## 2.0.2-pre7 — 2.0.2-pre6 + the mosaic PLL keeps only the corrector's walk after an engagement (T-407)

- **A slot keeps lip sync when its picture moves while the corrector steers (T-407).** live-transcoder and cor-3 2026-10-20,
  both on pre6: MV_2x2_RAV slot 2 (OAN) was restarted by sync_check at +2.2 s. After an outage the corrector's ceiling
  engaged and the slot's PLL yielded to it; the slot's video then fell 2.4 s behind its audio, nobody followed it, and when
  the engagement ended the PLL took its whole +3.18 s reading as the new zero. The PLL now keeps only what the corrector's
  own walk accounts for (its reading at the yield plus −Δcorr, held within the walk) and corrects the rest as usual.
  Kit (sync_vdelay_2400, 2x2 mosaic): pre6 slot 2 by content −2197 ms to the end, pre7 back to the corrector's held
  +163 ms after one 2.3 s pad. A clean outage during an engagement: pre6 +246 ms, pre7 +166 ms (= the corrector's walk).
  Tracks that never engage are unchanged. `PTV_NO_BIAS_CAP=1` reverts.

## 2.0.2-pre6 — 2.0.2-pre5 + corrector ceiling on the edit ledgers (T-404), silent audio-only erase undone (T-395)

- **The corrector's starvation ceiling is not reset by the PLL's own steps (T-404).** live-transcoder MV_2x2_RAV slot 2
  (2026-10-19) sat at R ≈ +1.1 s from 17:36, all of it the video edit ledger, while each PLL ACQUIRE swung the measured term
  ±150–430 ms for 10–80 s and restarted the 15-min flatness span (72 of 102 restarts); the ceiling engaged at 21:19. The
  span now judges flatness on the ledger part of R (ev − ea). Replaying the logged sequence: 21:20 (= live) → 17:51.
  `PTV_NO_CEIL_LEDGER=1` reverts.
- **An audio-only erase over silence is undone (T-395).** A backward audio step without a video partner is erased and the
  relabel check decides what the sensor reads; over silence it has no verdict and the corrector had to steer back after its
  dwell — never, on a restless input (glo-1 Atlântico_TV: −99 ms for 11 h after a rejoin; Fé_TV 10-18 the same shape). Now
  S of audio is dropped at the door while the audio there is silent (within 10 s), single input; a steady tone keeps the
  old path. Kit repro (106 ms real repeat inside digital silence on the ruler): pre5 +107 ms late, pre6 0.0 ms.
  `PTV_NO_RLUNDO=1` reverts.

## 2.0.2-pre5 — 2.0.2-pre4 + no label edits in a stream's damage phase (T-402), a mosaic's dead cell honours -freeze_max (T-385 row 16)

- **A slot / channel keeps lip sync through a corruption storm (T-402).** Live 2026-10-19, both canaries on 2.0.2-pre4:
  MV_2x2_RAV slot 2 played its sound 1.1 s early after a 50-min corruption storm at the origin (content −1130 ms). During
  the storm every video PES was corrupt and the few intact ones came 2-3 frames apart: the demux learned its "normal step"
  (33 → ~87 ms) and delivery cadence (→ ~850 ms) from them, absorbed every repeated label as an 87 ms backward step and
  erased 792 ms of a real hole as "flowing" — +1092 ms on the video labels, 0 on the all-discarded audio; the PLL then
  aligned the labels. In a stream's damage phase (a corrupt packet of it discarded in the last 3 s) the demux now learns no
  step / cadence, absorbs no video backward step under 1 s (the labels stay as sent) and keeps a video hole whole. Replay of
  the real slot-2 source under the RAV production command with a duplicate-sender storm: video label edits +40 s → 0, slot 2
  by content −40.3 s → within ±70 ms. Revert: `PTV_NO_DMGSTAT=1`.
- **A mosaic's dead cell honours `-freeze_max` (T-385 row 16).** It turned to bars after a fixed 5 s; the default stays 5 s,
  `-freeze_max inf` keeps the cell's last picture. With `-freeze_max 2` a slot gap shows bars 2.9 s earlier.

## 2.0.2-pre4 — 2.0.2-pre3 + mosaic servo band ±6 on house-rate slots (T-343, T-397), honest lipsync= while stalled / filled (T-389), mosaic decoder damage re-primes (T-393), mosaic captions on their picture (T-396)

- **Mosaic slots stop stepping back and forth (T-343, owner 2026-10-18).** The residence servo acted on burst noise: real
  multicast/SRT arrives in bursts, a slot's buffer swings −6…+3 pictures around its target, and the servo held / skipped a
  picture on every swing (live-transcoder Grid_2x1 sources over SRT, 38 min: 130 / 69 steps per slot, net zero, ~70 %
  alternating). The servo now averages the occupancy over ~10 s (`PTV_RES_OCC_AVG=256`) and acts only on the excess beyond
  ±6 pictures (`PTV_RES_DEADBAND=6`): same window, 0 / 1 steps, no slot ran dry, lip sync unchanged. A FIFO drained at the
  house rate keeps its content delay whatever its depth — only a hold or skip moves the picture — so the wider swing shifts
  nothing. Kit (3 runs each): mv04 clean / gap_20 / flapping 3/3 (2.0.2-pre3: 0/3, 0/3, 2/3), mv05 gap_10 3/3. Revert:
  `PTV_RES_DEADBAND=0 PTV_RES_OCC_AVG=1`.
  **Only on slots at the house rate (T-397).** On a rate-converted slot (59.94 in a 29.97 mosaic — the RAV layout) the
  cadence estimate takes ~40 s to converge and the sound follows a step only by the slow 2.0.1 slew: under the band its
  buffer swelled to 38-42 pictures (target 29), the picture 250 ms late and the sound 130-147 ms early from ~20 to ~45 s
  after start (MV-01, 5 runs of 5), then stayed at the band's edge (+100…150 ms). Rate-converted slots keep the 2.0.2-pre3
  servo (MV-01 end lag 33 ms 3/3). `PTV_RES_BAND_ALL=1` = the band on every slot.
- **Mosaic captions go on air with their picture (T-396).** CC→teletext captions of a mosaic slot were stamped on the
  slot's content index, while the cell shows that content later by the slot's real picture lag: one frame early on
  2.0.2-pre3 (MV-01 slot 0 median −33 ms), 4-5 frames under the band. They now wait for the slot's own cell to show their
  frame — the path single input (T-100) and mosaic copies (T-342) already use: MV-01 −17…0 ms. `PTV_NO_MV_CCVMAP=1` reverts.
- **`lipsync=` reads `--` while there is nothing to compare (T-389).** A single input whose source is STALLED, and any
  track being filled with silence (`afill=`: no source audio), printed a number that was the hold's or the fill's own drift:
  glo-1 Atlântico (a source gone 83 % of the time) read −1…−2.6 s on `src=stalled` lines and was restarted by sync_check
  PIN twice on 10-18; live-transcoder Grid_2x2 slot 2 (its source dropped the audio PID) read a flat −237 ms. Replay of the
  Atlântico capture: 12 numbers on 91 stalled lines → 0 of 90. The corrector ignored both states already, except its
  15-minute starvation ceiling, which engaged on the filled track (frozen, nothing moved): it now skips a silence fill too.
- **A mosaic slot whose video is damaged inside a clean transport keeps lip sync (T-393).** A bit-flipped SPS (one
  16x640 picture, then ~2 s undecodable) emptied the slot's buffer; decoder errors were not counted as the slot's damage, so
  it was not re-primed: the servo refilled it one held picture per ~2 s, the picture slid +480 ms and the audio chasing it
  ended −64…−69 ms early (2.0.1 / pre2 / pre3 alike). Decoder errors now count as the slot's damage → the T-350 re-prime holds
  the picture through the damage (kit mv sync_vsize: slot 0 PASS ×4, was FAIL ×4). Single input already handled this (T-373).

## 2.0.2-pre3 — 2.0.2-pre2 with the A/V corrector engaging at 40 ms (was 80) + a decoder error no longer ends the channel (T-390)

- **The corrector engages at 40 ms (T-391, owner 2026-10-17).** At 80 ms a steady residual of 46-75 ms was never corrected
  (fleet, 245 single-input channels: Euronews +46, DiverCity −68, Racer_Select −71, Fé_TV −75 ms) — visible to attentive
  viewers (ITU-R BT.1359 detectability +45 / −125 ms) and outside GOALS #2 ±25 ms. Engage still needs the offset to hold
  5 min + 3 min without source events; the corrector steers to ±20 ms and parks, so 40 leaves 20 ms between the two
  (no engage / park cycling for the 12 channels at 20-40 ms). The re-anchor paths keep 80 ms. `PTV_RSCORR_ENGAGE_MS=80`
  reverts.
- **A video decoder error no longer ends the channel (T-390).** An error the decoder reports when a frame comes out (frame
  threading returns a damaged frame's error there) ended the decode thread, and with it the whole run: a clean `done`, exit 0,
  no reason logged, ~0.5 s after a long stall's damaged return. Fleet: 8 cases in 10 days (cor-1 Fintech_247 ×5, glo-2
  EMBED-Fintech, cor-1 Western_Bound_Portugues, glo-1 TV_Mundial), each a wrapper restart with a dark spell. Now
  `[PTV-VDEC] in0 decoder error on output (...) — frame lost, decoding continues`, counted as damage like an input-side
  error (the ffmpeg CLI does the same). A live input whose decoder does stop now says so (`[PTV-SRC] ... the video decoder
  stopped`). Localized by code-path elimination; the production trigger has no local repro yet — the new line names it.

## 2.0.2-pre2 — 2.0.2-pre1 with the mosaic audio follow OFF (canary regression) + the relabel-check fix (T-391)

- **Mosaic audio follow is opt-in again (`PTV_RES_FOLLOW=1`).** On the live-transcoder canary (2.0.2-pre1, 2026-10-17) the
  residence servo stepped every mosaic slot ±1 picture every ~10-60 s, alternating (real multicast arrives in bursts: a slot's
  buffer swings ±8 pictures within seconds and the servo's trim follows it), and the follow turned each step into a 42 ms
  silence pad or cut — ~6 audible gaps a minute per slot. Mosaic audio is back to the 2.0.1 behaviour; everything else in
  2.0.2 stays. The follow returns once it acts on lasting steps only.
- **Averaged servo occupancy as a canary experiment (`PTV_RES_OCC_AVG=256`, default off).** Feeding the servo a ~10 s average
  of the slot's buffer should stop the back-and-forth steps; not measurable locally (the Mac loopback cannot replay the 1080i
  bursts), so it is measured on one canary mosaic first.
- **A RELABEL verdict needs clear evidence (T-391).** A real ~100 ms audio repeat (glo-1 Multivisão, HLS segment overlap) scored
  0.47-0.58 and was called a relabel at < 0.5: the sensor then ignored the erase's +100 ms for good (several of them: ~+400 ms
  on air by content cross-correlation while lipsync= read ~0). RELABEL now needs corr < 0.3 (`PTV_RL_RELABEL_MAX`); between,
  no verdict: the corrector decides. Replay: +100 ms → −15 ms after ~11 min (pre1: +100 ms for good); the relabel / repeat
  gate keys unchanged.

## 2.0.2-pre1 — 2.0.1-pre1 + a mosaic starts with a dead slot, mosaic picture steps keep lip sync, a video PID move recovers

- **A mosaic starts without waiting for every slot, and a late slot joins without a restart (T-386).** Each slot
  acquires on its own; `-start_on any` (mosaic default) starts when one slot is live and the others have had
  `-slot_wait` (default 120 s; `-start_on all` / `-slot_wait inf` = the old behaviour). A slot not there yet shows
  bars and carries a continuous silent audio track on its PID (no sync_check DEAD_AUDIO_TRACK); it does not freeze the
  other slots' corrector. When its source arrives the slot binds in place: decoders opened on its own threads, its
  jitter buffer primed, its audio continuing from the end of the silence (gap filled exactly), pictures in another
  size scaled to the cell (a reshaped source through bwdif was memory-unsafe). 2.0.1: slot 2 60 s late = the whole
  mosaic dark 61.5 s; slot 2 never = no output at all; production cor-2 Curiosity dark 12 h+. Now: output at
  `-slot_wait`, the joiner in sync from its first picture. The wrapper (transcoder `ptv-202-wrapper`) no longer exits
  2 for a mosaic slot without video at probe when ptvencoder is >= 2.0.2.
- **A mosaic slot's sound follows its picture's residence steps at once (T-343).** The cadence servo shows a picture
  twice (hold) or skips one (decimation) to keep a slot's jitter buffer at its depth; the slot's audio followed that
  ±1 picture step only through the PLL's slow slew, so the slot read −30…−40 ms for ~10-13 s after each step: ~20 s
  after a clean start (the gate's "multiview clean b −37 ms"), after damage, after a join. The audio now pads / drops
  the same amount in whole audio frames at once (remainder carried). Residual: the step reaches the sound about one
  jitter buffer (~1 s) after the picture — at most ~1 s at −40 ms instead of 10-13 s. Only on slots at the house rate
  (converged cadence estimate within 2 %): on a rate-converted slot (25 in 29.97, 59.94 in 29.97) the holds /
  decimations are its cadence, not steps — it keeps the 2.0.1 behaviour. `PTV_NO_RES_FOLLOW=1` reverts.
- **No more hold/decimate chatter on clean mosaic slots (T-343).** After the servo had drained or filled a picture,
  the slot's display phase sat exactly on the tick edge and the ±1 picture occupancy jitter flipped it every frame: a
  picture shown twice then one skipped, every ~2 ticks, for minutes, on slots with a clean source (2.0.1 servo, clean
  slots: up to 565 hold/skip pairs in 120 s). The step back now needs the phase a quarter tick past the edge
  (hysteresis); one-way cadence patterns (25 in 29.97, 50 in 25) are unchanged. `PTV_NO_RES_HYST=1` reverts.
- **A source that moves its video to a new PID recovers at once (T-387).** The demux saw the new video PID but kept
  waiting on the silent old one: a single input was off air ~60 s (read timeout → LOST → RESHAPED → exit 4), a mosaic
  cell stayed dark until a restart (cor-3 Curiosity Now 2026-10-08). Packets on a newly announced video PID while the
  bound video has been silent >= 2 s (25 of them) force the reopen: single input exits 4 for the wrapper's re-probe
  ~3 s after the move, a mosaic slot reopens and rejoins.

## 2.0.1-pre1 — 2.0.0-pre22 + A/V sync that never moves synced audio, the 2.0.0 triage residuals and the wrapper review

- **A source audio relabel no longer moves synced audio (T-087, owner rule GOALS.md #3).** A backward audio label step is
  erased (content cannot run backwards); the sensor reads A/V in the source's label domain, so a pure relabel read as a
  desync: a −300 ms relabel made the corrector move the synced audio −292 ms (live: TruBLU on both canaries read
  −65…−77 ms for hours while in sync). At each audio-first erase the decoded audio is checked: after a real repeat the
  S ms before the seam come again, after a relabel they do not (10 ms RMS envelope, the first S after the seam against
  the S before, other lags must not match as well). Relabel → the sensor follows the erase (`[PTV-RELABEL]`); repeat or
  no verdict → as before. 900 s keys: 600 ms relabel → lipsync +0, corrector never engaged, ruler max 3 ms; 512 / 341 ms
  real repeats → REPEAT, corrected to +0.8 / +8.2 ms. `PTV_NO_RLCHECK=1` reverts.
- **No sound 1.43 s early and no 3.32 s video PTS hole after a long loss (T-381).** Only a fresh PES tail (< 1 s) carries
  its wall gap; no re-prime (house 0.77x) while the source is damaged. 50 % loss for 100 s: lip sync −1429 ms → PASS.
- **One picture with a corrupt timestamp no longer shifts the output clock (T-383).** A decoded picture more than two
  steps ahead of the last is held for one picture and restamped between its neighbours when the next one comes back
  (59.94, one PES +0.347 s: a 0.37 s video PTS hole, a 367 ms PCR step and the audio hard-shifted +316 ms → none).
  `PTV_NO_VOUTLIER=1` reverts.
- **A corrupt timestamp near half the 33-bit wrap no longer shifts every later frame by 2^33 (T-320).**
- **A corrupt multi-frame audio PES timestamp is reverted, not padded (T-329)** — the revert stays armed for the
  PES's frames (16 packets); 29.97 roll-up bitflip: audio +91 ms for good → 0.2 / 0.6 ms.
- **No AAC hole at the first soft compensation (T-357)** — the swr compensation stage is created at graph build.
- **Clock-follow arms only when the occupancy servo is pinned for 2 min (T-090)** — the coarse estimator's ±5000 ppm
  noise made 8-20 false follows a day on jittery channels (latency ±0.3-1.4 s, PCR ±0.5 % off for minutes).
- **Roll-up captions on their picture (T-319)** — cc_dec real-time latency 0 (was 200 ms): teletext +167 / +184 ms →
  +0.0 ms at 29.97 / 59.94. `PTV_CC_RT_LATENCY_MS=200` restores the old cadence.
- **Subtitles and cues:** a subtitle / cue read before its stepped picture takes the step (T-332, bstep −120 ms → 0); DVB
  subtitles keep their own timestamps through a video-only outage (T-358: lavf's `fix_teletext_pts` only for inputs that
  carry teletext); the subtitle on the last picture before a hold is released (T-360, released on the demux thread).
- **Shorter dark wire at a stall onset (T-099):** a copied audio track's gap fill engages after 1 s on a damaged input
  (Cinestar 10 % loss: every PID ≤ 0.47 s); a mosaic slot whose input reads nothing gets its fill after 1 s (slot audio
  dark 1.19 → 0.21 s).
- **Steady burst sources keep their cues and captions on their pictures (T-361).** The bank's top-up read video_q at
  the last arrival plus frame_q now, ran the house fast through each pause and repeated 1-3 frames a cycle (81 in 900 s,
  SCTE-35 cues 1-3 frames early). It now uses the margin sampled at the last video arrival and stops 1 s under the
  door's max delay. 10 s bursts for 900 s: 0 repeats, cues 0..0, no door cut.
- **A start-up caption is no longer bumped behind a keepalive (T-366)** — the keepalive stays the release's 1 s window
  behind the output (startstall marker 12: +168 ms → 0).
- **Mosaic: a slot's lipsync= no longer reads +20 s after its input returns (T-362)** — held pictures are not measured;
  the reading reseeds 1 s after the pictures move again (sync_check's pin rule fired on the old reading).
- **No relabel verdict across an audio format switch** (gate26 found it: a stereo → mono splice read as a relabel left
  the audio +192 ms; the check now gives no verdict when the decoded layout changes inside its window).
- **The default GOP (no `-g`) is 2 s of the output rate, rounded** (was 58 frames at 29.97, 118 at 59.94); the wrapper's
  fallback start now leaves `-g` to ptvencoder.

## 2.0.0-pre22 — pre21 + bit-flipped SPS / audio PTS / subtitle PTS, flapping and damaged sources keep picture, sound and structure

- **A bit-flipped SPS frame rate no longer moves the video labels (T-371).** The per-stream absorber took the packet
  duration (from the SPS / SEI timing, no CRC) as the expected step: one flipped bit gave an IDR's GOP 360 ms (another
  seed: 32 s) per frame, every normal step read as a backward step and was absorbed — +8 s / +735 s of video labels and
  lip sync −8 s after recovery (since T-088, pre9.7). The measured step comes first now; the duration is only the
  fallback before one is known.
- **A bit-flipped SPS picture size no longer freezes the picture for good (T-373).** One 16×640 picture in a 640×360
  stream failed the deinterlacer, lavfi closed the link and every later frame vanished. A picture in another size /
  format than the graph input is dropped (`[PTV-VDEC]`); 2 s of it is the source's real change → exit 4 for a re-probe;
  a graph that takes frames for 2 s and returns none → exit 4 (`[PTV-VGRAPH]`). Single input; the mosaic needs its
  own test first.
- **One bit-flipped audio PTS no longer leaves the audio 0.3 s early (T-370).** An 11-frame AAC PES over LAYERA's
  outlier cap of 8 kept the flipped timeline and freed 299 ms of good frames, then GLUEVETO erased the whole pad. The
  cap is one PES (16 frames) and GLUEVETO erases only what the flush added (min(pad, relabel)).
- **Mosaic residence deadband (T-343) — built, OPT-IN (`PTV_RES_DEADBAND=1`), default OFF = the pre21 servo.** The
  residence servo steers at 0.1 % per picture off target, so a slot born one picture under its target holds one picture
  after ~500 pictures (a 40 ms audio step the corrector slews back; mosaic sync_clean keys at the ±25 ms bar). A ±1
  picture deadband removes it (A/B: off 3/3 FAIL −25/−26 ms, on 3/3 PASS +0 ms), and T-343b aims the deadband and the
  refill after a gap / damage at the occupancy the slot settled at (mv05 sync_gap_10 −28 ms 4/5 → 5/5 PASS). But with
  the deadband a slot ran −30 ms for the 10 s after a FLAPPING input (mv04 sync_flapping 6/6 with it, 0/3 without, pre21
  0/3) — a new lip-sync error, so the release keeps the pre21 servo; T-343 stays open. `[PTV-RES]` logs the first three
  residence holds per slot.
- **No AAC overlap where the audio resumes after a source stop or burst (T-374).** The first real audio frame after a
  hold fill or a burst cut sometimes landed up to 24 ms behind the audio already fed (which tick the fill stops on is a
  wall-clock phase): the graph door trimmed only steps back over 25 ms, aresample carried the rest as a backward label and
  the encoder wrote one overlapping AAC frame — gate keys passed or failed run to run on the same media (stop_10,
  stop_20, bursty_20, burstjump). The door now trims any step back over 1 ms (label rounding stays below it).
  rich25b/sync_stop_20: 12/12 PASS (pre22 without it 4/11 FAIL, pre21 1/12).
- **No 2 s video timestamp hole on a flapping 50 fps source (T-377).** The video gap fill repeated frames into a content
  gap inside the frame queue only up to 2 s; the outage path starts at the 3 s stall threshold, so a gap in between
  was leapt. At 50 fps a 2 s flap is 101 lost frames = 2020 ms → one 2.04 s video PTS hole (25 fps: 2000 ms, filled).
  The fill now reaches the stall threshold.
- **One bit-flipped subtitle timestamp no longer stops the subtitles (T-378).** A DVB subtitle PES read 1540.7 s
  between 49.5 and 51.5 s; it waited for the video to show that content and every later subtitle waited behind it
  (54 subtitles + 17 clears lost to the end of the run). A copied packet stamped more than 10 s past the newest
  audio / video the demux has read is a corrupt timestamp (a real one is muxed with its picture and sound): dropped,
  `[PTV-VMAP]` logs it. (Not the picture on air: a 20 s burst puts real subtitles 29 s ahead of it.)
- **The audio does not go dark for 2 s while a damaged source loses its audio (T-379).** The silence fill engaged
  after 2 s without audio packets while video flowed (above the 1-2 s interleave blips of clean sources). Under loss a
  missing audio stretch is lost audio: AWE capture, 10 % loss, source audio absent 2.56 s → the output AAC PID dark
  1.81 s. While the input is damaged (corrupt video, or a corrupt-discarded packet on the track, within 5 s) the fill
  engages after 1 s: 0.77 s. Clean sources keep 2 s.
- Release gate (night 2026-10-15/16, frozen media set `513a76f41757`; loudlive on every production-graph key, wire
  PID-dark bar 1.5 s): kit24 (`860a8b7`) and kit25 (`c7234fa` = kit24 + content age against the resumed sender's own
  schedule, real captures replayed on their own PCRs) with the final non-mosaic code side by side with pre21 — kit25:
  **0 regressions, 19 fixed** (231 keys); every one of the 31 mosaic keys on this build twice (kit25): 0 regressions vs
  pre21. Each fix's regressions were re-run under gate load against pre21 in the same round (flaky keys: 18/18 PASS).
  5.4 h local soak (flapping source, ~390 LOST + reopen; dead source): 0 exits, RSS / threads / fds flat. Remaining
  failures are identical on pre21 and all have a T-number (T-332, T-358, T-360, T-361, T-375 by design, T-381 new, the
  mosaic cross-slot / mv01 teletext residuals). Report: test-results/pre22-night-20261016/REPORT.md.

## 2.0.0-pre21 — pre20 + no timestamp holes after a start-up backlog, the 2.0.0 logging

- **A start-up backlog kept under the delay pin no longer leaves video timestamp holes (T-367).** cor-3's pre20 restart:
  ten channels dropped 38–168 frames 31–34 s after start. The start-up window (the frame queue lossless for the first
  30 s) closed on its timer while the start-up backlog still filled the queue, and drop-oldest shed the rest — video
  only, so the video timestamps jumped (fixture `sync_startstall_11`: holes up to 5.4 s). The window now closes once
  30 s have passed and the backlog has drained into the queue; it drains at the 0.6 % catch-up, the depth door bounds it.
- **A start-up cut that begins after the first picture is erased too (T-368).** Azorse_TV started with 11.6 s queued,
  went over the 12 s pin once on air, and the door cut kept a 12.9 s video timestamp hole. A door cut is erased while
  the source stays live, whenever it began; a source pause inside the cut still keeps it as a hole repeated through.
- **Logging for 2.0.0 (T-369; owner: the default log is the status line every 10 s, otherwise only when something
  happens; PTV_DIAG may carry anything).**
  - New: `[PTV-START]` — when the first picture went on air, with source live / set-up (GPU + encoders) done / first
    picture decoded and the content queued behind it; when the start-up window closed (a kept backlog says so) and when
    that backlog drained. `[PTV-FRAMEQ]` — a frame queue starts / stops dropping its oldest pictures (count). The
    burst-door resume line says whether the cut is erased (source stayed live) or kept as a hole (source paused).
  - Identical consecutive log lines collapse to "Last message repeated N times" (also with PTV_LOG_TS).
  - Moved to PTV_DIAG (they repeated on a healthy channel): the mosaic per-slot `[PTV-RSYNC]` every 30 s (its R is the
    stats line's inK:lipsync), `[PTV-CLOCK] estimator unlatched`, `[PTV-PULLDOWN]` arm/disarm (the stats `pd=` carries
    it), the `[PTV-EMPTY]` sub-2 s summary and its 5 s "still empty" heartbeat (`[PTV-SRC] still STALLED` covers outages).
  - `[PTV-LIPSYNC]` (DIAG) only on single input, once per stats period: on a mosaic slot its err was the async pad, not
    lip sync. `[PTV-DOORDBG]` (DIAG) prints on a state change, `[PTV-AFLOW]` once per stats period.
  - Removed: the `[WUCR] active` start-up line, the `[PTV-AVSYNC2]` probe (`PTV_AVSYNC_PROBE`), `[PTV-SWRDELAY] sensor
    armed`.
- Release gate (gate22, frozen kit `e127726` on the frozen media set `9b168c694c4e` — the first gate on byte-identical,
  checksummed media; pre21 and pre20 side by side, 221 runs each): **0 binary regressions**. The three keys that differed
  repeat identically on both binaries (3 runs each): `rich50b/sync_kill_return_20` 2/3 on both (the harness killed the
  sender by the wall clock 0.1 s after a caption — made content-exact since), `rich25b/sync_bursty_20` 3/3 on both (a
  phase-dependent single AAC overlap, T-374), `mv02/sync_gap_20` 2/3 on both (T-343). Pre-existing failures the new media
  exposed, identical on pre20: a bit-flipped SPS frame rate moves the video labels (T-371) and a bit-flipped SPS picture
  size freezes the picture for good (T-373) — both fixed for pre22.

## 2.0.0-pre20 — pre19 + a restart or one burst no longer banks a channel for hours, start-up backlog without a timestamp jump, a reopen crash

- **A restart or a single burst no longer leaves a clean channel banked for hours (T-363).** cor-3's all-channel pre19
  restart: 32 channels waited 7 s for their GPU while the reader queued ~12 s of video. The depth door cut that
  backlog, and its own drop span counted as a 13.8 s source stall, which armed the burst bank at 12 s for 6 h on six
  clean sources: 25–490 repeated frames an hour since (0 on cor-1, same sources). Packets the door drops now count as
  arrivals. A single ≥ 3 s stall still arms the bank for that event (it keeps picture and sound together while the
  catch-up burst is absorbed), but that bank holds only what came, adds no latency, and retires after 10 min; the
  absorbed delay drains at the 0.6 % catch-up (one 6 s pause: 5.5 → 1.4 s over 13 min, was 1.3 → 9.6 s and held). A
  second stall within 30 min, or a cadence of stalls, is a pattern: the bank fills as before. The bank now retires
  after 1 h of quiet instead of 6 h.
- **A start-up backlog no longer leaves a 13 s timestamp jump (T-364).** The same restart: the door's cut of the
  start-up backlog was read as a real source hole, so the video timestamps jumped 13 s while the audio padded, and an
  HLS packager would log a discontinuity on every segment after it (~34 000 warnings in the fixture). A cut that began
  before the first picture was on air, while the source stays live, is now erased like a splice. Cuts after the start
  are unchanged (a burst source's silence is still repeated through).
- **No crash at an input reopen while subtitles / SCTE-35 wait (T-365).** The output thread read the input's stream
  table to release waiting sparse copies; a LOST reopen closes the input under it (SIGSEGV). Present since pre18; the
  copies now carry what they need from the bind.
- Release gate (frozen kit `ead0bc9`, all 212 runs, on the patched candidate with all eight patches): against
  pre19 **0 regressions** in the binary, 2 fixed — the 5 flagged runs are a multiview lip-sync median at the ±25 ms edge
  (−26.2 vs pre19 −25.0 ms, same per-marker spread), the 59.94 low-motion checker (T-354; reruns PASS on both kits) and the
  rules file's known roll-up teletext intermittent (reruns PASS 2/2). New fixture cases `sync_burst_once_6` /
  `sync_startstall_12` settle (pre19 fails both); `sync_bursty_20` PASS on all six rich media.

## 2.0.0-pre19 — pre18 + bursts longer than the delay pin, start-up burst copies, dead mosaic cell bars, EPG reopen, no audio step-back

- **A burst longer than the max delay (12 s) keeps lip sync (T-316).** A source sending more content at once than the
  pinned output delay overflowed the queues, and each queue shed on its own — video whole GOPs, audio its oldest
  frames — so picture and sound lost different content: 20 s bursts came out −2.5…−6.5 s (25 fps) / +2.9…+6.4 s
  (59.94) off. The demux now cuts at arrival: once the content held between the read and the picture on air passes
  the max delay, every stream drops what arrives; video resumes at a keyframe, the rest at that keyframe's content.
  Each 20 s burst then plays ~13 s and shows bars for the rest of the pause, in sync. The cut needs the frames actually
  queued to hold the max delay too, so a timestamp jump (a real loss, a corrupt PTS) never triggers it. Residual: a
  subtitle on the very last picture before such a cut can be dropped. A rejoin skip now counts the pause
  itself toward the delay and keeps the burst bank's depth. `PTV_MAX_DELAY_MS=0` keeps every burst (no cut, no skip).
- **Subtitles and SCTE-35 of a start-up burst go out on their pictures (T-316).** A bursty source delivers its first
  6–10 s at once, before the first frame is decoded: every subtitle / cue of that burst was dropped. They now wait for
  their pictures like every later one (bursty_6 at every rate: DVB sub 4–6, SCTE-35 5, DVB clear 3 were lost).
- **A dead mosaic cell shows the no-signal bars (T-355).** A cell with no fresh picture for 5 s showed black —
  indistinguishable from a live channel sending black (Cinestar provider outage 2026-10-13). It now shows the `-hold`
  picture (EBU 75 % bars by default) in that cell; the other cells are untouched.
- **A source that returns with EIT no longer restarts the channel.** After an outage long enough to reopen the input,
  lavf can add a synthetic EPG stream (PID 0x12, outside the program) when an EIT section arrives within the probe;
  the reopen check read it as a reshaped source and exited for a re-probe (RAV on cor-3: ~25 s dark instead of bars
  and a rejoin). Trailing EPG streams are now ignored like any stream that appears after the open.
- **No audio overlaps after a long video-only outage (T-356).** When only the video stops for 30 s or more (the input is
  reopened), the rejoin moved the audio's timeline 2.1 s back: at 50 / 59.94 fps frames went backward into the encoder
  (8–54 AAC overlaps; loudnorm's lookahead had hidden it, loudlive did not — live on the canaries since pre18). Audio
  now never steps back where it enters the filter graph: the overlap is dropped, one forward cut, in sync.
- Release gate (frozen kit `ead0bc9`, all 212 runs, on the upstream-patched candidate with all eight patches): against
  pre18 **15 fixed** (start-up bursts `bursty_6` / `bursty_10` at every rate: SCTE-35 / DVB subs / clears no longer lost,
  audio PID no longer dark), **0 regressions** in the binary — the flagged ones are the kit's loudlive PROD graph
  (`ac3_bitflip_100` AAC hole: pre18 identical on this kit, T-357), the 59.94 low-motion checker (T-354; PASS 2/2 on pre19
  and pre18 with the fixed kit) and the pre9.9 control. A first gate on c32558cbca found a crash at every LOST reopen and
  false cuts of the depth door; both fixed (304c6227e5) before this gate. New `sync_bursty_20` (6 rates): lip sync /
  structure / SCTE-35 PASS everywhere; the subtitle on the last picture before a cut is lost at 29.97 / 59.94 (T-360).

## 2.0.0-pre18 — pre17 + switch overlap trim, burst-source startup, PES alignment, loudlive (opt-in)

- **A format switch on a low-latency audio chain no longer puts a backward audio step on the wire.** pre17 keeps the
  graph running through a switch; a splice that overlaps by less than 30 ms (an AAC encoder's priming frame, or the
  first frames after a rate switch still timed at the old rate) passed stock `aresample=async` as an overlap. loudnorm
  (the fleet default) hid it; without it (`SV_LOUDNORM=false`, loudlive) the switch suite failed 2 of 6. The overlap is
  now trimmed at the graph door over the switch replay; labels unchanged. Switch suite 16/16 on both chains.
- **Burst-source startup (T-316 part 1).** Audio decoded before the start (h0) was replayed only by the NEXT audio
  frame — on a bursty source the next burst, seconds later; it is now replayed at once (pre-h0 ring 256 → 576). The
  frame queue is lossless for the first 30 s, so a startup burst is buffered, never skipped (it was a video PTS hole).
- **Every video and audio PES carries data_alignment_indicator (T-325, new patch 0007).** Metropolitan's monitor counted
  "Align. err" on every ptvencoder output (0 on provider channels): lavf's mpegts muxer set the flag only on subtitle /
  data PES. Muxed size and content unchanged; FATE lavf-ts reference updated.
- **New filter `loudlive` (T-353, new patch 0008) — not used unless a channel opts in** (ptvencoder.sh
  `SV_LOUDNORM_LIVE=true`): loudnorm's gain law without its 3 s lookahead, so the audio PID no longer goes dark ~3 s at
  every input pause (bursty sources: max audio gap 0.06–0.20 s vs 2.9–3.2 s). Same level as loudnorm within 0.2 LU on
  3.6 h of channel audio, −2 dBTP (limiter at 192 kHz), 2.4× less CPU. Owner listening before any channel uses it.
- Release gate (frozen kit `6202071`, all 206 keys, on the upstream-patched candidate with all eight patches): against
  pre17, 5 fixed (vt/bursty; burstjump 50 / 59.94, kill_return_20 50 and gap2_10 59.94 content live share) and 3 changed:
  two multiview cases (mv02 gap_20, mv04 flapping) PASS 3/3 on reruns (known intermittents); rich2997b
  jump_return_50 loses one DVB subtitle (marker 20) intermittently — pre18 2 of 5 runs, pre17 1 of 8, pre16 0 of 4 (more
  reruns in the README). Package smoke = pre17's (+ low-latency switches, loudlive on bursts, PES alignment PASS).

## 2.0.0-pre17 — pre16 + audio format switches without a graph rebuild (sample rate, channel layout, codec)

- **A source audio format switch no longer rebuilds the -af graph (T-347 / T-348 / T-349).** Every source format is now
  converted (one swresample stage) to the track's OUTPUT layout at 48 kHz in front of a fixed -af graph, so the graph,
  loudnorm's state and the encoder never see the switch. Fixes, measured on the new local switch media:
  - mono ↔ stereo: lip sync stepped −192 ms after the switch (T-347) → within ±25 ms;
  - 44.1 / 96 kHz ↔ 48 kHz: holes in the output audio after the switch (T-348) → none;
  - every switch: the audio PID went dark ~2 s while loudnorm refilled after the rebuild (T-349) → no pause.
  The 5-frame confirm (hysteresis) and the re-anchor at the switch are unchanged; a torn-down graph (init failure)
  still takes the full rebuild.
- **5.1 sources on a stereo track are now downmixed BEFORE loudness normalization**, so they come out at −23 LUFS like
  every other source (pre16 normalized the 5.1 and downmixed after it: ~5 LU quieter). Audible change on channels with
  5.1 sources: they get louder, to the target. The downmix matrix is normalized (no clipping). 5.1 → 5.1 tracks and
  AC-3 / E-AC-3 copy: unchanged.
- **AAC inside one PES after a sample-rate switch is timed by its own header (T-348).** lavf times the continuation
  frames of a PES at the rate probed at open; after a switch to another rate they were mislabeled. The labels are now
  re-derived from the ADTS header once its rate is stable for 3 frames and differs from lavf's timing.
- **Mosaic slot audio format switch keeps the slot's lip sync (T-352).** The splice edit the demux absorbed at the
  switch is returned to the labels at the re-anchor (slot 0 of the local switch case: ≈0 ms after the switch).
- CPU: one conversion stage per transcoded track, ~3.5 % of a core per chain; 5.1 → stereo cheaper than pre16
  (loudnorm now runs on 2 channels instead of 6).
- Release gate (frozen kit `6202071`, the pre14 single-input + pre16 multiview keys): 206 runs on the dev build, and the
  rich-media timing block (97 runs) again on the upstream-patched build. No other differences from pre16: vt/bursty 3.0 s
  = loudnorm's hold on the 3 s line (reruns 3/3 PASS on pre17 and pre16); burstjump at 50 / 59.94 fps 3/3 PASS on both;
  rich5994b gap2_10 live share 0.886 vs 0.929 = a one-frame rejoin alignment that has flipped this checker since pre10
  (video output identical). Fixed: rich50b vnull_40 SCTE-35 timing.

## 2.0.0-pre16 — pre15 + no audio-cut ping-pong on mosaic slots with recurring small damage; 0007 folded into 0002

- **A mosaic slot with recurring small corruption no longer gets an audible audio cut after every damage event (T-350,
  canary soak of pre15).** pre15 corrected every post-freeze offset from 20 ms with a one-step drop/pad; the readings sit
  on the ±1 picture-frame quantum, so on 25 fps slots in a 29.97 mosaic with a corrupt packet every few minutes it
  ping-ponged (cor-3 MV_2x2_Curiosity_Channels: ~21 cuts / h, 42 of 44 right after a freeze; pre14 2.5 / h). Now a small
  offset (20 ms up to the normal ACQUIRE floor) is cut at most once per 2 minutes per slot; otherwise the PLL average is
  re-seeded at the measured level and the inaudible resampler steer walks it off (~6 s). Above the floor: unchanged.
  New local case MV-06 (one lost datagram every 6 s): cuts 5 → 1 (25p slot), 9/8 → 2/2 (25i slot in 29.97, one of them
  the startup snap); 1 % / 10 % loss, the PES-tail cut and MV-04 unchanged from pre15.
- **Patch 0007 (SCTE-35 cue on its frame with B-frames, T-346) is folded into 0002** — canary-confirmed on cor-3 AWE Plus
  (NVENC -bf 2). Same source tree as pre15's 0002 + 0007 (verified tree-identical); the series is 0001–0006 again.
- Single-input: unchanged.

## 2.0.0-pre15 — pre14 + multiview slot recovery: a slot's source restart, a damaged return, packet loss on a slot

- **A multiview slot's source restart keeps lip sync from the start (T-339).** A restart steps the slot's A/V offset by
  seconds in one reading; the step inflated the PLL's noise threshold to its 1500 ms cap and the ACQUIRE waited ~8 s for
  the EMA to climb: the audio 1.3–2 s early for the first ~10 s (every build). When 32 raw readings agree but sit far
  from the EMA, the EMA is re-seeded at their median (not in the first 30 s). MV-04 kill_return_20, first 10 s:
  −1769…−1903 ms → −4…−7 ms (3 runs each, 2 lanes, pre14 interleaved).
- **The outage of a damaged multiview return is counted once (T-350a, canary Grid_2x2 Cinestar cell, 10 s gap).** The
  first audio frame after a gap can be the corrupt pre-gap PES tail with its old label; MP2 / AC-3 decode it (AAC rejects
  it). It read "behind the fill", the slot's silence fill was judged a hold (+8 s), and the real return was padded by
  the whole outage on top (+10 s): the cell's sound late / silent ~10 s, then a 10 s PLL drop. A forward step of at least
  half the hold within 1 s now undoes it. MP2 slot, cuts that split an audio PES: pre14 +8.0 s hold + 10.0 s pad, 4–5
  flashes without sound → +2.0 s pad, lip sync 0.0 ms in the first 10 s.
- **Packet loss on a multiview slot no longer leaves its audio off (T-350b, canary C4 / C5).** Lost frames drained the
  slot's jitter buffer (no dry spell, so no re-prime) and the ±2 % servo refilled it over ~75 s after the loss — the
  picture slid while its audio chased it — and the slot's PLL acquired 0.6–2.5 s on readings taken during the loss. Now
  a damaged slot (corrupt video in the last 5 s) 3 frames short of its primed depth re-primes at once, the slot's PLL
  takes no readings and makes no correction while the slot is damaged (+3 s), and its first agreeing clean window is
  corrected at once. 1 % / 10 % / 50 % loss on MP2 and AAC slots (6 runs): 30–60 s after −70…+466 ms → +0.4…+0.7 ms,
  first 10 s −2.6…+2.7 ms. Also gone: the first 10 s after a 20 s gap return (+34 ms → 0.0).
- Single-input: unchanged (every change is in the multiview compositor / the multiview audio-follow PLL).

## 2.0.0-pre14 — pre13 + the video-only hold ends on new content

- **No 17 s of silence after a video-only outage (T-345, a race left in pre13).** The hold that keeps a video-only
  outage's repeated frames out of house_skew was cleared on the first frame after the outage — the pre-gap PES tail,
  old content (T-074). For that one frame house_skew was the whole outage (+17.9 s for 39–102 ms, probe); an audio
  frame crossing the AVLOCK door in that window stepped +17.95 s and aresample filled it with 17 s of silence (59.94
  vnull_20, 2 of 2 runs on the regenerated media; whether an audio frame crosses is chance, at every rate). The hold
  now ends on the post-gap content jump (> 1 s), or after 3 fresh frames when the video comes back contiguous.
  vnull_20 lip sync at 25 / 29.97 / 50 / 59.94 (59.94 ×2); vnull_40, gap, kill_return, stop, audio_gap, flapping PASS.

## 2.0.0-pre13 — video-only outages, SCTE-35 on its frame with B-frames, multiview captions / subtitles / returns

- **A video-only outage no longer silences the sound (T-345).** 20 s with the video PID gone and the audio flowing
  (shorter than -lost_after): pre12 put out 18 s of silence and then A/V +20 s. The rejoin classifier judged the second
  packet after the gap, still a pre-gap tail frame, called the return a delivery burst, the burst armed the 12 s bank,
  the bank switched the wall evidence off and the real 20 s hole was erased as a splice. Now up to two more tail frames
  are skipped, and the wall evidence stays on for one PID's gap while the input itself keeps flowing (the banked /
  deep-prime path showed the same erase: 15 s of silence). vnull_20 lip sync passes at 25 / 29.97 / 50 / 59.94.
- **SCTE-35 at a video-only outage's return (T-335).** The PCR rides the video PID: cues read while only the video is gone
  carry no time (after an input reopen) or a stale one (the last PCR). They were placed with the read-time stamp
  (+8.8…8.96 s off) or the pre-outage offset (+2.07 s); now they wait for the video's offset. Two cues released on
  the same frame are both sent. vnull_40: every cue +0.0 ms at four rates.
- **SCTE-35 cues on their frame with a B-frame encoder (T-346, patch 0007).** The muxer shifts every packet by the
  encoder's first negative dts (2 frames with -bf 2, production NVENC); the splice time inside the section did not
  move: every cue landed 2 frames early (x264 -bf 2: −80 ms at 25, −66.7 ms at 29.97). The SCTE-35 section writer
  now adds the muxer's shift to pts_adjustment. VideoToolbox / no B-frames: unchanged (0).
- **Multiview CC→teletext captions on their own frame (T-338).** The mosaic path stamped captions with the page-known
  time (+300 ms) and keepalives bumped them: caption screen time was 300 ms short on every slot; now 0 ms (MV-01, 4 runs).
- **Multiview copied subtitles on their slot's picture (T-342).** A copied DVB sub rode the slot's house_skew while
  the cell moved on the mosaic timeline (25i slot in a 29.97 1x2: −37…+111 ms); it now waits until its cell has shown
  its content (the single-input rule). Every sub and clear +0.0 ms (MV-02, 3 runs).
- **A multiview slot back from an outage, a flap or a restart keeps lip sync (T-339).** It showed its first returning
  frame from an empty jitter buffer and the ±2 % servo refilled it over ~60 s: the picture slid ~0.9 s while its audio
  chased it; and the PLL's one-shot correction was sized on a still-converging average (padded 1386 of ~1750 ms on a
  restart) and TRACK walked off the rest at 10 ms/s. Now a slot back from an outage or a > 0.5 s dry spell keeps its
  slate until the buffer holds its primed depth (cap 3 s), and the correction is sized on the median of the last 32
  readings. 30–60 s after the event (3 runs each): flapping −81…−87 → −0.8…−1.5 ms, restart −76…−82 → −1.0…+0.6 ms,
  gap_20 −74 → −1.4 ms. Left: the first 10 s after a gap_20 return (+32…+34 ms on 3 pairs). PTV_NO_MV_REPRIME=1 off.
- **A source restart keeps lip sync (T-336).** The wall-evidence split erased each stream's own flowing part of the
  relabel; a restart does not cut the streams at one point, so audio's erase came out up to 123 ms short (sound late
  for good). One source event now gets one erase. jump_return_50 within ±2 ms at four rates (11 runs).
- **Short gaps and flapping (T-321, T-327).** A short gap's return kept the gap-grown house_skew at the audio door
  (flashes without sound); a clean cut on a flapping 50 fps return leapt the clock (1.68 s video hole). Both fixed.
- Known, not fixed: the first 10 s after a multiview slot's gap return (+32…+34 ms on 3 pairs, T-339), T-343 clean-start
  step (−37 ms), cross-slot wire delay (T-340), a cue / DVB sub exactly at a video-only outage's return at 50 / 59.94, audio format switch findings
  (T-347…T-349), bursts > 6 s (T-316).

## 2.0.0-pre12 — heavy packet loss: bars and silence until the input plays cleanly; pop-on captions use the teletext row

- **Heavy loss no longer opens holes in the output (T-324).** Canary 2026-10-11, Cinestar 50 % datagram loss for 60 s:
  a 5.8 s video PTS hole, a 6.1 s AC-3 hole and AAC 8 s behind the video on the wire, then a burst (the packager
  errored). Locally the same 50 % for 60 s failed 6 of 9 damage patterns on pre10 and pre11 alike (the gate had run one
  pattern, which passes). Two causes, both measured: (1) a decodable fragment ended the hold while the input was still
  at 50 % — the video then waited seconds for a keyframe outside the hold and the clock leapt (4.1 s hole), or the
  delivery gates held picture or sound for 10+ s; (2) the copied AC-3 parked through the hold was released on a rejoin
  "settled" by a classification made mid-hold, 200 ms before the post-rejoin house_skew existed — its first packets
  went 21 s ahead of the picture and the real track was dropped behind them (AC-3 holes 9-22 s). Now (owner: "we could
  send bars and silence with 50% loss") a hold whose input sent damaged video — 5 or more corrupt video events since
  the hold began; a clean outage's return carries one — ends only after the video has played cleanly for 1 s (no
  corrupt data, no pause, no missing frame: after heavy loss the decoder silently drops every 4th frame for a while),
  bounded at 5 s without corrupt data; until then the output stays on bars and silence and resumes once, at live,
  picture and sound together. A parked AC-3 run is released only when the video has shown its content. 9 of 9
  patterns pass. PTV_HOLD_CLEAN_MS (default 1000; 0 = off).
- **A bit error in one video timestamp no longer moves the output (T-320, partly).** A video PTS more than 1 s from its
  own DTS is a corrupt label: dropped, the frame keeps its DTS (29.97: a 46.5 s video PTS hole, subtitles and SCTE-35
  lost for 30 s). An outlier flush puts each stream's continuity back to its last plausible kept packet (the median of
  its kept timestamps, then the chain within 1 s — the largest one could itself be a second outlier: +93 s at 50 fps).
  Still open: the 25 fps bit-32 flip, 59.94 sparse copies after an outlier.
- **Block-mode captions keep their time (T-322).** A paced block took its due time from the faithful path's debounce
  fields, which block mode never updates: every block carried the run's first caption time and ~35 % were dropped as
  late (NTD, pre11). No channel runs block mode today; the option stays fixed.
- **Pop-on captions are re-flowed to the teletext row (T-023b, owner: on by default).** The source's line breaks are made
  for a 32-column 608 screen; a teletext row holds 36. A pop-on caption is re-flowed only when that saves a row or
  removes a one-word row; the words and their order never change, a dialogue turn keeps its own row, the caption keeps
  its lowest row, markup inside a row leaves it as sent; roll-up and paint-on untouched. TruBLU (6 min): pages with a
  one-word row 35 → 0, rows 219 → 171. PTV_CC_NO_REWRAP=1 off.
- Known, unchanged from pre11 (3 runs each): a burst longer than the delay ceiling resumes with ~0.83 live share after
  the skip (sync_burstjump at 50 / 59.94) — a separate task.

## 2.0.0-pre11 — subtitles, SCTE-35 and captions on their frames; a pause never leaves delay or pictures without sound

(T-313…T-316 were numbered T-101…T-104 in the first pre11 candidate e87867cf8e; those numbers belong to 1.2.0 items.)

- **Copied subtitles, SCTE-35 cues and CC captions land on their own video frame (T-100, T-314).** They were stamped with
  the house-vs-content skew of the moment they were read, but their video goes on air one pipeline latency (~3 s)
  later and the skew moves in between (holds, rejoins, bursts). New timing fixtures (ruler media at 25/29.97/50/59.94
  with numbered SCTE-35 cues, DVB subtitles and EIA-608 captions) measured on pre10: after a 20 s pause DVB subs
  +3.9 s and SCTE-35 up to +3.5 s, after flapping subs +0.6 s, after each outage of a double outage ~10 subs pinned up
  to +9.4 s behind the subtitle PES left open across it; on 6 s bursty input 32 of 47 captions dropped by the mux guard
  (1.2.2 identical). The master now records where every fresh frame went on air; sparse copies and captions wait until
  the video has shown their content and take that output time (SCTE-35's pts_adjustment by the same offset). Content
  never shown (inside a hold, the lone pre-gap tail frame) is dropped instead of misplaced; SCTE-35 is always sent.
  29.97 VT fixtures: SCTE-35 and DVB subs +0.0 ms in every scenario, teletext at the designed +300 ms, bursty captions
  47/47. PTV_NO_VMAP=1 reverts.
- **The first caption after an input stall is on time (T-098).** Keepalives during a stall ran on the wall clock while
  the output gained ~2 s less; the first caption after the return was bumped behind them (+1.4 s). They now follow the
  output position.
- **Copied AC-3 survives a source pause (T-313).** The delivery gate was sized without copied audio and dropped it
  silently when full (20 s pause: ~51 s of AC-3 lost, 8 of 18 segments without audio). Sized for 300 s per copied
  track; drops are logged ([PTV-DLV]) and shown as dlvdrop=.
- **A pause never leaves delay or pictures without sound (T-315; owner rule 2026-10-10: the output delay is pinned).**
  Bursty input is still absorbed up to the bank ceiling (12 s). A source pause beyond it was kept as delay for good
  (20 s pause: content age 3.0 → 20.4 s; 45 s: 22.9 s; never drained), and the audio of the sender's catch-up burst was
  dropped as "during the hold" while its pictures played (5 s pause: 5 s of pictures over silence; 20 s: 21 s). Now
  the catch-up audio is kept (only when the input came back as a BURST: under heavy loss damaged fragments keep
  "returning" during a long hold — Cinestar 50 % loss, kept, queued 32 s of audio behind the delivery gate and the
  channel came back with no sound; they are dropped as before), and a pause that would hold more than the ceiling skips the catch-up to the live content —
  all streams to one video keyframe, bars a moment longer, picture and sound together. A source that does not catch up
  within 2 s resumes where it is. Fixtures: 20/45/90 s and two 20 s pauses keep content age at 3.0–3.1 s with no
  pictures over silence; 5/10 s pauses keep their delay (inside the ceiling) with sound; bursts over 12 s: NOT fixed —
  repeated runs are bimodal (20 s bursts, 6 runs: 2 with audio dark ~3.5 s, 4 with audio dark 7–10 s and lip sync
  4–8 s off; one-run figures earlier said 3.3–3.5 s), T-316. Still open: bursty start-up and > 8 s burst structure (T-316), flapping returns. PTV_MAX_DELAY_MS sets the
  ceiling (0 = keep every pause as delay, as pre10 did).
- **Captions on their own picture, for their full time (T-318, T-312).** A pop-on caption went on air 300 ms after its
  picture (the assembly wait, T-096) while its erase went on air on its own frame, so every caption lost 300 ms of
  screen time (owner: "300 ms less is significant and can influence reading"). The wait only decides when the page is
  known; the page now takes the output time of the frame it belongs to (pop-on: its EOC; roll-up: its last character).
  Looking the caption up by "content + 300 ms" also let a caption whose picture went on air just before an outage
  follow the pre-gap tail frames shown after the hold (+8.3 s); it is now matched to its own frame (and dropped if its
  moment has passed). v2 timing media 29.97: pop-on captions and erases +0.0 ms in clean, double outage, pause,
  restart and flapping; screen time = the source. Roll-up +166.8 ms (was +266.6): cc_dec's real-time mode reports the
  screen at most every 200 ms (T-319). The 1 Hz keepalive (no picture) now stays 500 ms behind the output: stamped
  ahead of a caption still on its way it pushed that caption one frame late (restart, +41 ms).
- **No 80 ms lip-sync step after a short source pause (T-317).** The rejoin map compared each returning frame with the
  very next house tick, but a sender's catch-up burst decodes ~3 s ahead of the output: the ~74th queued frame looked
  "ahead of the house" and contiguous content was shifted 80 ms (sync_stop_5: sound 80 ms late for 5 s, then a snap;
  pre10 too). The comparison now uses the tick the frame will actually be shown on (after the frames already queued).
  Real outages map exactly as before (sync_gap_20 2.20 s, the second of two outages 0.32 s, lip sync 0.0 ms).

## 2.0.0-pre10 — multiview slot audio through a full slot outage (T-093 part 2)

- **A multiview slot whose source stops altogether keeps its audio on the wire (T-093, part 2).** The slot's audio
  PID was dark for the whole outage (its demux thread is blocked in the read, so the part-1 fill never ran) and the PLL
  padded the hole in one burst at the return. The compositor now drives the slot's silence fill (no fresh frame for 1 s,
  nothing decoded for 2 s). A source that comes back where it stopped (a restart mapped onto the old timeline) continues
  at the fill's end and the hold stays out of the PLL's content pairing; frames of a fill phase are skipped by the
  pairing (they leave loudnorm after the return and froze the ACQUIRE of the real return offset). Multiview fixtures vs
  pre9.9: slot audio dark gap_20 20.5 → 2.4 s, kill_return_20 20.8 + 7.2 → 2.5 + 1.5 s (PLL pad 18.9 → 1.3 s, first
  lip sync −875 → −180 ms), jump_return_50 51.8 → 2.3 s; single input unchanged.

## 2.0.0-pre9.9 — subtitles survive a stall that keeps its delay (T-095); multiview slot audio fill (T-093 part 1)

- **Subtitles no longer disappear after a source stall that comes back contiguous (T-095).** Racer_Select (cor-3,
  2026-10-09): two ~25 s source stalls were rejoined as BURST and kept their repeats as house_skew (+53 s). Captions
  were stamped from the bare content index, i.e. that far behind the subtitle stream, and the muxer dropped every one
  as a backward timestamp — only keepalives on air until the restart. Captions now carry the video's own display
  offset. Fixture `burstjump` on a Newsmax2 capture with `-cc_extract`: 22 dropped caption packets → 0 new ones, no
  20 s caption gap; on a clean run every caption page is identical to pre9.8.
- **A multiview slot whose source stops only its audio stays audible on the wire (T-093, part 1).** Grid_2x2
  (live-transcoder, 2026-10-09 12:26): the slot's audio PID went dead for 4.5 min and sync_check restarted the mosaic.
  The single-input silence fill (audio absent 2 s while video flows) now runs per slot: dead PID 10.6 s → 2.2 s on the
  fixture, lip sync unchanged after the return. Still open: a slot whose audio AND video stop.

## 2.0.0-pre9.8 — a video-only outage keeps the live audio (T-076)

- **Audio carries on unchanged while only the video is gone (T-076, psi_only class).** A source that keeps sending PSI
  and audio but no video (video PID gone 40 s): pre9.7 stretched the live audio behind the repeated picture (house_skew
  +34 s, a 22 s audio delivery hold), lip sync was gone for ~23 s after the picture returned and the backlog was then
  cut (3–5 s silent); psi_only failed 3 of 5 runs. Now repeats while video packets are gone and the source's audio
  keeps arriving do not move house_skew (counted like cadence residence, cleared when content moves again). The 30 s
  no-video reopen stays (its PES-tail flush gives the rejoin its LIVE LOSS class; removing it — tried as the first
  pre9.8 candidate — made psi_only silent 37 s after the return). Fixture `sync_vnull_40` (ruler mode `video`: recovery
  = the picture's return): no pairs for 23 s → lip sync from the return on std / prod / VT graphs; psi_only 4/4.
  Residual: audio is silent for a few seconds during the reopen (the picture is frozen then). `PTV_NO_VO_HOLD=1` reverts.

## 2.0.0-pre9.7 — multiview slot rejoin keeps its audio (T-089), both-stream backward step erased on both (T-088), stats drop= on single input

- **The stats line's `drop=` counts again on single input.** Drop-oldest at the frame queue counts into the decode
  thread's per-rung counter; the single-input stats line and [PTV-DIAG] printed the video context's own counter, which
  nothing writes — `drop=0` on every single-input channel whatever happened (found while localizing the 0.84 s start
  step on the T-084 media: 20 frames dropped, `drop=0` shown; now `drop=20`). Multiview unchanged (it already printed
  the right counter).

- **A multiview slot that comes back after a long outage on a new timeline has its audio back with the picture
  (T-089).** Daily on MV_2x2_RAV (RAV restarts at PTS 0 after ~24 h, read as the 33-bit wrap): the slot's picture
  returned but its audio stayed off for ~50 s — the A/V pairing for the PLL still held the slot's pre-outage video, so
  it read the returning audio as 50+ s early and padded the outage a second time (then dropped ~55 s of real audio).
  Three fixes, multiview only for the first and last: the pairing ring restarts when the slot's content steps by more
  than 2 s; a cut that leaves two old frames before the new timeline no longer loses the outage's wall-clock evidence
  (the second old frame took it, so video erased the hole while audio kept it: audio 51 s late); and for 10 s after a
  restart, audio older than the returned video by more than 1 s (the silence that bridges the outage, drained in a
  burst) is not paired. Local fixture: pre9.6 audio +51 s late → returns on the same frame, +7 ms 10 s later; a
  −130…−220 ms residual 10–30 s after the return is the compositor's post-return re-delay (T-091, 2.1). Live 1.2.x logs
  show the same mechanism.

- **A source that steps both audio and video back ~100 ms keeps its lip sync (T-088).** Racer_Select's stitched
  source backs both streams up at content boundaries (43–84 times a day). Video's step measured from the previous
  packet was only −67 ms, under the 80 ms backward bar, so only audio was re-based: audio 85–107 ms late per event,
  stacking until the corrector's 5-minute dwell. The backward test now measures from where the packet was expected
  (one frame after the previous one), so both streams cross and the shared amount is erased on both. Fixture
  `sync_bstep` (three −120 ms both-stream steps): pre9.6 +360 ms late → 0.0 ms. The wider test also caught the return
  from a corrupt PES timestamp that lavf had split into three AC-3 frames (copied AC-3 +91 ms on the bit-flip fixture);
  the one-packet outlier rule now also recognizes a return to the pre-excursion timeline up to 16 packets later.

## 2.0.0-pre9.6 — lip sync after a flapping source (T-075), honest lipsync= after holds, no wire pause at an audio stall (T-085)

- **The video delivery hold keeps its latency through an audio stall (T-085 follow-up).** pre9.5.1 floored stall
  releases at the measured audio lateness less the due band; with bursty audio delivery packets normally become due
  well before that (probe: due age ~0.6 s vs floor 1.1–1.7 s), so every audio idle paused the wire for its whole length
  (sync_flapping up to 1.1 s on the NVENC-like graph, bursty 1.04 s). A stall now keeps the head's age at stall onset —
  the actual latency — and video leaves one-for-one as it arrives; due releases set the latency again once audio flows.
  No learned value: nothing to collapse (the pre9.4 trap behind the Grid_2x1/Newsmax2 restart loop) and nothing to
  over-estimate. NVENC-like graph (VideoToolbox, no B-frames + loudnorm): wire pauses ≤ 170 ms on every fixture
  (flapping 1125 → 168 ms, bursty 1036 → 75 ms), hold on a clean source 1.5–1.6 s, spread median ≤ 0.2 s.
- **A flapping source ends in sync (T-075).** The audio's jump got a GAP verdict first (labels carry it, the content
  path pads) and propagated, so no audio leg could ever cross; the video glue cycle that armed afterwards waited six
  extensions for it, released one-sided and erased −2.000 s, while the audio step was later folded −2.197 s at the door
  — one source event, two remedies (#50's defect in the other order) → −192 ms for good on every build. A video-only
  cycle whose missing sibling jump is a gap verdict is now disbanded like #50 (packets released unrebased, the jump
  stays in the labels, both content paths pad, stamped as damage so the video gap fill covers it). Ruler −192 → 0.0 ms.
- **lipsync= reads right after holds and folds (T-075).** The sensor's 30 s EMA covered deliberate label steps
  (house_skew at a hold or rejoin map, glue folds) while the demux edit ledger moved at once: minutes of false readings
  (canary NTD drop −12.7 s, flapping −1.8 s, gap_20 +1.6 s) although the instantaneous R equalled the ruler. Both sides
  now smooth only the measured residual; on flapping RESYNC then also corrected the residual (before the root fix).
- **A damaged AAC frame can no longer mute the track for good.** Bit flips inside a valid packet can decode without an
  error into samples ~47,000× full scale (+93.6 dBFS, sync_ac3_bitflip_100 s1); loudnorm's live gain follows the
  INTEGRATED loudness, which one such frame raises for the rest of the programme → the transcoded track sat at −103 dB
  until restart (plain ffmpeg + loudnorm does the same; loudnorm is the fleet default -af, so 1.2.x is exposed too). A
  decoded float frame above +18 dBFS or non-finite is now muted (timing kept, the damage shows as silence) and counted
  as damaged audio; `[PTV-ADEC] … impossible samples … muted`. Found by the first gate with loudnorm in the prod mode.
- **No AAC hole at a source audio format switch (T-083).** The 0.23 s hole (every build since pre9.3) came from three
  losses at the rebuild: the 5 frames confirming the new format were dropped, the old filter graph was freed without
  draining, and a real 0.15 s source gap at the splice had no history in the rebuilt graph for aresample to pad. The
  confirming frames are now held and fed to the rebuilt path, the old graph is drained and cut at the real content end,
  and a source gap at the switch (≤ 2 s) is filled with silence. Standard graph: no hole; loudnorm graphs: 0.055 s left —
  inside loudnorm's own EOF flush (its buffered tail comes out with a 54.7 ms timestamp jump, probed).
- **A copied track absent at the start is continuous from the first frame (T-084 rest).** pre9.5 started on such a
  source (T-084) but its AC-3 PID was simply missing until the first packet: 5 of 8 segments without audio and the
  CDN-side segmenter could not read the stream's parameters. After 2 s without a packet the track now gets silent frames
  from the video's start, following the video output position (a start-up backlog runs ahead of the wall clock), and the
  gap up to its first real packet is bridged. T-084 media: AC-3 gaps 0, 0 of 8 segments miss audio, HLS segmenter OK.
- T-077 rest: the copied AC-3 −40 ms tick after a BURST rejoin is gone (sync_ac3_stop_10 std + vt: AC-3 0.0 ms) —
  resolved along the way by the pre9.4 copy changes.
- Harness: `T056_PROD=1` now runs the fleet loudnorm chain (it ran the old compressor chain — the prod gate never
  exercised the audio latency the video hold absorbs); `T056_PROD_ENC=vt` = VideoToolbox without B-frames (no
  lookahead, like NVENC).
- Still open (pre-existing, every build since the 1.0.1 corrector, 1.2.x included): a genuine −300 ms source audio
  RELABEL (content continuous) is correctly re-based by the demux, but the label-domain sensor reads −300 ms and the
  corrector acts on it after its ~8 min dwell — measured on a 15 min sync_arelabel run: ruler 0.1 → −292.1 ms for
  good (corr −292 ms, PARK). Needs a content-side discriminator or a decision on the corrector's authority (T-075 b).

## 2.0.0-pre9.5.1 — hotfix: the video delivery hold no longer collapses to 0 (sync_check DESYNC restart loop)

- **Live 2026-10-07 (pre9.5 canary):** Grid_2x1 (live-transcoder) and Newsmax2 (cor-3) restarted every 7–20 min — the
  sync_check monitor read the wire video 2.1–2.6 s ahead of audio (`DESYNC`, threshold 2 s); every `[PTV-VDLV]` line
  said "steady latency (0 ms)" while the other 39 channels held 0.3–2.4 s. Cause: pre9.4's stall rule (T-083 step 5:
  while audio delivery is idle 150 ms, held video keeps leaving at its steady latency). The steady latency learns only
  at normal (due) releases; on a channel whose audio delivery idles >150 ms every couple of seconds in normal operation
  (large audio PES, loudnorm's 100 ms quantum, bursty input) the stall releases emptied the queue at ~80 ms before any
  packet became due, so it never learned and the hold stayed at 0 — video went out a whole loudnorm latency early.
- **Fix:** during a stall, held video never leaves earlier than the measured audio lateness less the due band (the
  enc-vs-delivered skew sampled only while audio delivery is fresh, `v_flow_ema`, − the 300 ms due band = the age a
  packet becomes due at) — the steady hold can no longer collapse; the 150 ms stall threshold and
  the rest of step 5 are unchanged. (A threshold adapted to the channel's delivery gaps was tried and dropped: under
  loss the long gaps raised it to ~3 s and switched the stall rule off when it was needed — 13 wire gaps ≤1.2 s on
  sync_loss_100.)
- Local A/B, loudnorm production graph (lib.sh `T056_PROD=1` now runs the fleet `PTV_AF` — it ran the old compressor
  chain until now, so the prod gate never exercised loudnorm's latency): bursty source wire A/V spread pre9.5 +1.22 s →
  −0.12 s; clean unchanged. Bursty input keeps pre9.2's ~1.2 s wire pause per HLS-segment cycle (audio has no bank;
  pre9.2 identical) — open.

## 2.0.0-pre9.5 — start on a damaged source (T-084); the video gap fill only where content was lost

- **T-084: a start on a damaged source no longer exit-loops.** A copied AC-3 / E-AC-3 / MPEG audio / AAC track whose
  parameters the probe never saw (Cinestar_Premiere 2026-10-06, two senders on one group) made the mpegts header fail
  ("sample rate not set" → exit 1 every ~27 s, zero output); it is now declared 48 kHz (the frames carry their own
  layout) with a `[PTV-SRC] copy #N … no parameters from the probe` line. Local repro: the AC-3 PID nulled for the first
  30 s of `sync_ac3.ts` — pre9.4 exit 1 at 8.5 s, no output → alive, content live 100 %.
- **The video gap fill acts only on damage-era frames.** That same start (8 s probe → a 6.4 s backlog in a full frame
  queue) showed the fill holding the cursor against the cushion servo: 2 s moving / 10 s frozen for the whole run. A frame
  decoded within 5 s of a corrupt video packet/frame now carries a `ptv_dmg` mark (per frame, so every rung decides
  alike); a content gap in front of an unmarked frame keeps the old leap (a backlog drain, a start-up wait).
- **Video decoder errors count as damage evidence.** Bit flips inside valid packets never set the corrupt flag: with
  the mark keyed on corrupt packets only, frames lost to them were unmarked and their gap was leapt again
  (sync_ac3_bitflip_100: one 0.36 s video PTS hole). A decode error on send_packet or a frame with decode_error_flags
  now counts too, and so does a source timeline step the demux re-bases (DISCONT absorb / LAYERA flush — `fwd_pts_jump`
  keeps its fill: no 0.64 s hole).
- Still open: a copied track absent at the start stays absent until its first packet (no silence before it); after a
  long start-up probe the first frames still step once (0.84 s, as pre9.3).

## 2.0.0-pre9.4 — linear output whatever the input (T-083)

Owner rule (2026-10-06): the output is always fluent and linear — video one frame per tick, every audio track
continuous, PCR in spec, no pauses; damage shows only as content — and lip sync is back within ±25 ms once the input is
clean. Measured with `test-scripts/t056/structcheck.py`.

Gate (2026-10-07, `test-scripts/t056`, 43 runs on the standard AND the production filter graph — T056_PROD=1: bwdif,
720p, loudnorm, x264 with 2 B-frames like NVENC -bf 2): ACCEPTANCE (exit/wire/content/structure/lip sync) PASS on every
outage, loss and bit-flip fixture incl. copied AC-3 and bit-flip seeds 1–5 (seed 4's +64 ms residual since pre9.2 is
gone) and Cinestar 50 % loss / 180 s; misses: sync_flapping −192 ms (T-075, every build), Cinestar loss content share
0.88 (still shots in the film: clean Cinestar shows the same FROZEN windows), psi_only extra 2 s silence in 2 of 3 runs
(video_q GOP shed after the reopen, T-076 class, pre9.3 has the 3 s part), audio_format_switch one 0.23 s AAC hole at
the rebuild (pre9.3 identical; its video hole is gone), reshaped_return exit 4 (by design).
- **Step 1, copied AC-3 continuous through damage while video flows.** A copied frame up to 1 s behind where the track
  already is (the overlap a damaged PES leaves) is dropped — it used to be bumped 1 tick past the previous frame,
  stacking frames on one instant; a frame up to 3 s ahead gets the gap filled with silent frames first (nothing real
  dropped). Both windows widen by the house_skew change since the last real frame (the copy rides it: a video content
  leap dropped house_skew 1.08 s → 0 under loss = an overlap of exactly the skipped content). Holes longer than 2 s of a
  gap-free video run (no usable packets, lost or corrupt-discarded) get timely silent frames from the demux thread, the
  transcoded NBS rule and threshold; a bursty source stalls every PID and never triggers it. Logs: `[PTV-SRC] copy #N
  (ac3) kept continuous: …`, `… gap fill: no usable packets for 2 s while video flows`. `PTV_NO_COPY_GAPFILL=1` reverts.
  Cinestar 10 % loss (production audio path): AC-3 holes 14 (max 8.5 s) → 0, overlaps 0, transcoded lip sync −12…+20 ms;
  fixture `sync_ac3_loss_100`: AC-3 holes 92 / overlaps 200 → 0 / 0; Cinestar clean identical (no fill fires); Cinestar
  bursty AC-3 holes 7 → 0 with no timely fill and no real frame dropped; the six copied-AC-3 fixtures keep lip sync PASS on
  AAC and AC-3 (kill_return_20's AAC +96 ms is T-082, same with the fill off).
- **Step 2, nothing on the wire before the start.** The first AAC packet carries the encoder priming (1024 samples =
  −21.3 ms) and was stamped negative whenever audio starts within 21 ms of the anchor (Cinestar −18.7 ms) — the 33-bit
  field wraps it to 95,443.7 s, the scale of the 2026-10-06 grid DESYNC readings (−95,274 s) that made sync_check restart
  live outputs. The mux thread drops any packet with dts < 0 (`[PTV-MUX] … dropped a packet stamped before the start`).
  Cinestar clean: structcheck PASS (was FAIL on the wrapped packet).
- **Step 3, a content gap is filled, not leapt.** Frames lost or corrupt-discarded at the source left a gap INSIDE
  frame_q; the next frame was stamped past it on the very next tick — a hole in the output video PTS (0.88 s under 10 %
  loss; the PCR rides it, so "PCR > 40 ms" was this) — and frame_q drained early (starvation dups later). The output
  clock now parks that frame and repeats the held one up to its slot: the source's own timing, latency unchanged, the
  repeats are residence (held_extra) so house_skew and the audio do not move. Relabels never reach it (DISCONT < 1 s,
  LAYERA > 1 s re-map them in the demux); gaps over 2 s keep the outage path. `[PTV-VFILL] N frame(s) repeated into
  content gaps`; `PTV_NO_VGAPFILL=1` reverts. 13 fixtures: video holes 0 everywhere, PCR max 40 ms everywhere (was up to
  880 ms), sync_loss_100 wire pauses 7 (max 1.08 s) → 0, starvation dups under loss 341 → 0, lip sync PASS on every
  loss/bitflip/outage fixture (AAC and AC-3); clean / bursty never fill; sync_flapping (T-075) −192/−477 → −192/−192 ms.
- **Step 4, the copied AC-3 starts with the video.** A copy arriving before h0 exists was dropped, and h0 is set at the
  first DECODED frame, ~1 s of input later: the copied AC-3 began 0.92 s after the video (first 6 s segment 85 % AC-3).
  Copies are now parked while the video is unanchored (the existing park; released at the first fresh frame, what
  precedes the anchor still dropped). Fixture AC-3 start 0.965 → 0.027 s, structcheck PASS; Cinestar bursty 6.58 →
  0.86 s; Cinestar clean unchanged (0.024 s).
- **Step 5, no wire pauses.** Localized with temporary probes (clock loop, pacing, encode, mux queue, writes): (a) the
  video delivery hold (§7.5b) froze the WHOLE wire while audio delivery stalled — the track lost, before its silence
  fill delivers at 2 s (sync_audio_gap: mux queue empty 725 ms, the only vdlvhold=603 ms of the run); while audio
  delivery has been stalled 150 ms, held video now keeps leaving at its steady latency (EMA of the hold age at normal
  releases + 80 ms; `[PTV-VDLV] audio delivery stalled … the wire stays continuous`); the steady hold of a late-but-
  flowing audio path and the 6 s audio-death escape are unchanged (Cinestar loudnorm: vdlvhold 2168 ms, no stall line).
  (b) the ~330 ms pause at an outage ONSET (T-077, ~1.5 s on the fleet) was lavf's interleaver holding video up to
  max_interleave_delta (200 ms) for the audio that had stopped — no stage of ours stalled; 200 → 50 ms (331 → 108 ms;
  the delivery gates already align audio with video). sync_gap_20 331 → 103 ms, sync_audio_gap 721 → 151 ms, flapping
  331 → 275 ms, stop_20 280 → 112 ms; 10 fixtures + Cinestar clean/loss: structure PASS (loss: 3 residual 0.16 s video
  holes at the loss start, open), PCR ≤ 40 ms on the fixtures, lip sync PASS.
- **Step 3 follow-up, the gap check runs on every pop.** Under damage a surplus (already-played) frame often came first
  and the frame decimation popped next sat behind the gap — 3 residual holes (0.12–0.16 s) at the loss start on
  Cinestar 10 % loss; that tick now shows the surplus frame as decimation always did and the repeats start on the next
  tick. Cinestar 10 % loss: video holes 3 → 0, structcheck PASS (video, AAC, copied AC-3), PCR ≤ 40 ms.
- **The cushion servo reads content, not frame count, under damage.** The lip-sync "transient" after loss was the
  sensor, not the output: the flash+beep ruler reads 0.0 ms (±0.1) before, during and right after 10 % loss with the
  fill on and off, while lipsync= peaks +75 ms (fill on: ~76 % of Cinestar frames are repeats, which the sensor counts
  as late content by design) or −49 ms (fill off), each decaying on its 30 s EMA. The ruler found a real latency effect
  instead: content age 1.2 → 1.86 s at the loss onset (draining ~5 ms/s). Cause: frames lost inside frame_q made the
  frame COUNT read 8 of 24 while the content it spans was unchanged, so the WUCR servo re-primed (house 0.77x).
  While corrupt packets/frames are seen (5 s window) the servo now uses the content span (newest queued frame − output
  cursor, up to 2 s over the count); clean sources and film cadence keep the count. Loss onset 1.2 → 1.38 s (was 1.86;
  pre9.3 dropped to 0.42 s by leaping); the remaining +0.18 s is a real ~0.9 s decoder-output stall under loss that the
  cushion re-prime refills by design. Ruler lip sync PASS, structcheck PASS (fixture + Cinestar).
- **Step 2 fix — B-frame video keeps its opening IDR.** The before-the-start drop is keyed on the presentation time:
  B-frame video (production NVENC -bf 2) opens with its IDR at pts 0 and dts one frame earlier, and the dts-keyed drop
  removed that IDR (output began on a non-IDR; HLS segmenter 144 warnings). Found by the new production-graph fixture.
- **Step 6, long damage with holds — every audio track stays on the wire.** Cinestar, 50 % datagram loss over 180 s
  (three holds of 55–107 s with LIVE phases between): AAC was absent from the wire for 75 s and the copied AC-3 for good
  after the last rejoin (wire A/V spread +68 / +148 s — the sync_check DESYNC class). Measured causes, in turn:
  (a) the hold fills rode house_skew, which a LIVE LOSS rejoin map pulls back while a dead track's last real label
  stays put (all AAC corrupt) — the target fell 67 s behind the door. The fills now ride g_dup_out_us: the output time
  on ticks whose content did not advance (dups, hold pictures) — what house_skew grows by, never stepped back. (The
  whole output position was tried first: it also counts fresh ticks, so every routine 120 ms stall filled over real
  frames about to arrive.) (b) real audio fragments surviving the damage while the source HOLDS were stamped with the
  hold's house_skew: AC-3 108 s ahead of the output, and one AAC frame 88 s after the last double-counted the outage —
  aresample padded ~1000 frames ahead of the video, the delivery FIFO (1024) filled and the non-blocking AC-3 copies were
  dropped for 30 s. While the source holds and a track is being filled, its real frames are dropped (the fill covers
  that time; damage shows as bars + silence); buffering them for after the rejoin was measured worse (stale: −29 s
  re-label). (c) copy frames behind what is already on the wire (≤ 5 s) are dropped instead of stacked on one instant
  by the monotonic guard (127 after a parked run), and the fills start a full frame after the frame on the wire (they
  started 1 tick into it — one doubled frame every ~2 s). Structure PASS on the standard and the production graph.
- **Copied audio parks after a hold again; forward audio steps near damage are padded.** The hold-era copy drop ran
  after the arrival time was recorded, so the dropped packets hid the resume: the copy no longer parked until the rejoin
  map and its first real packets rode the hold's house_skew (+10 s) — ~160 frames stacked per rejoin
  (sync_ac3_gap2_10: 320 overlaps, caught by the new structure gate line). And a forward audio step within 3 s of
  damaged audio on the track is real missing audio — padded, never folded (pre9.3 covered only the fill resume): two
  such steps at 50 % loss looked like the non-converging ladder and were folded, deleting real time.
- Still open: 50 % loss on the small-PES sync media (sync_loss_500, damage 20..120 s) ends audio −1.1 s early after
  recovery (pre9.3: −3.4 s), with one 3.36 s video leap after a 3.4 s decoder starvation. Seen, not T-083: bursty Cinestar lip sync swings −45…−1,082 ms on every build (pre9.3 too).

## 2.0.0-pre9.3 — heavy packet loss no longer desyncs the audio (T-080 mechanism A)

Canary L3 (Cinestar, 10 % random datagram loss for 30 s): audio +1.67 s early, fixed by RESYNC only after 7.5 min.
Reproduced locally on a 4-minute Cinestar capture with the production audio path (AC-3 decoded → AAC through the
fleet loudnorm chain, AC-3 also copied, bwdif): audio **+3.2 s** early. Localized in the audio glue layer, two halves:
- **A1 (audio early): real gaps were FOLDED.** With most audio packets lost, the track goes undecodable and NBS
  silence-fill engages after 2 s; its synthesized frames pass the glue door and refresh its wall clock, so the real
  frame that resumes carries a ~2 s forward step with NO wall evidence. Two such resumes seconds apart looked like the
  non-converging "doubling ladder" (`[PTV-CONV] backlog grew … folded label-neutrally`) and were folded — real missing
  time deleted from the audio timeline (local: two folds, glue −3253 ms = R +3218 ms; canary L3 logged the same line).
  Now a forward step at a silence-fill resume counts as wall-evidenced (decoder evidence, not delivery timing): padded,
  never folded. `[PTV-AGLUE] … at the silence-fill resume = real missing audio — padded, never folded`.
- **A2 (audio late): damage overlap was ERASED as a relabel.** With packets missing inside an AC-3 PES the parser emits
  frames from corrupt data with extrapolated pts; the next intact PES lands behind that cursor. The 0.9.16.4 rule erased
  each such backward step as a relabel — keeping the garbage and pushing later audio late (local, after A1: 6 erases,
  audio −1.39 s, RESYNC needed). Now a backward step within 3 s of damaged audio on that track (decode error, corrupt-
  discarded packet — published per track by the demux, `g_adamage_wc` — or silence-fill) is dropped as overlap
  (aresample), not erased. Clean audio keeps the 0.9.16.4 rule: a genuine 70 ms relabel on clean audio is still erased
  (fixture `sync_arelabel_70`, identical to pre9.2).
- **LAYERA outlier rule widened (B3 follow-up):** a corrupt AUDIO PES carries its bad pts into every frame the parser
  cuts from it — AWE capture, 10 % bit flips: 4 frames on the "new" timeline then 20 back on the old one, with a video
  outlier in the same window → keep NEW baked vid_err 279 s (pre9.2: lipsync +280 s for good). Now ≤ 8 packets on the
  new timeline, more back on the old one, and the stream's last buffered packet back on the old one = outlier.

Results (local, pre9.2 → pre9.3): Cinestar 10 % loss +3.2 s → −28…+20 ms, no RESYNC; AWE 10 % bit flips +280 s →
−18…0 ms; fixture `sync_bitflip_100` 4/5 → 5/5 seeds (seed 4's +64 ms residual is a damage overlap now dropped); AWE /
Cinestar clean identical; TruBLU real splices (x264 replay, 12,275 frames) every LAYERA decision identical.
Gate (30 runs, sequential, VideoToolbox; same set as pre9.2): equal or better on every line — `sync_bitflip_100` seed 4
FAIL (+64 ms) → PASS, `sync_ac3_gap_10` wire gap gone, fewer outlier hits on seeds 2/3; every remaining flag identical
to pre9.2 (`sync_flapping` T-075, the 330 ms / 755 ms rejoin wire pauses, `fwd_pts_jump` 640 ms PCR step,
`reshaped_return` exit 4 by design, the loss PCR > 40 ms flags).
Unchanged known: AWE heavy-loss transient (−623 ms, converges in ~2 min, no bake), the 60–80 ms relabel dead zone
(below both the 80 ms absorber and the 60 ms glue threshold), and the OUTPUT STRUCTURE under loss — now localized
(`test-scripts/t056/structcheck.py`): the "PCR stutter" is video PTS holes (content_index stamps a content gap inside
frame_q as a leap; PCR max == max hole, 0.88 s), copied AC-3 holes (corrupt-discarded, no fill while video flows; 8.5 s
on Cinestar), plus wire pauses 0.3–1.1 s still to trace — the pre9.4 target (linear output whatever the input). Harness: `T056_AMAP` /
`T056_COPYA` (the source track the AAC is made from / an extra copied track), scenario `arelabel_<ms>`.

## 2.0.0-pre9.2 — one corrupt timestamp no longer moves a stream's timeline (T-080 mechanism B)

PES headers carry no CRC: one upstream bit error makes ONE packet's PTS/DTS lie. The T-081 corrupted-input fixtures
(`sync_bitflip_100`: one random payload bit in 10 % of the packets for 30 s, 5 seeds) showed three layers turning that
single bad value into a permanent change — measured, each confirmed by a trace, each A/B'd against pre9.1:
- **B1, packet layer (80 ms–1 s):** a video DTS 142 ms behind its predecessor was absorbed as a backward source step
  (+182 ms on every later packet); the next packet was back on the old timeline, read +182 ms "ahead" under the 1 s
  forward threshold, and nothing undid it → audio 200 ms early for good. Now the absorption is reverted when the next
  packet lands back on the pre-step timeline (within 3 normal steps), and a backward step that returns from a one-packet
  FORWARD outlier is not absorbed. `[PTV-DISCONT] … was ONE corrupt timestamp … absorption reverted`.
- **B3, LAYERA (> 1 s):** a 2^30-tick bit flip (11,930 s) opened a LAYERA cycle; the flush always kept NEW when both
  timelines had packets — old=32 new=1 → it discarded the good packets and re-based video by −11,930 s: **content dead
  for the rest of the run**. Now, if the jumping stream had ≤ 2 packets on the new timeline and ≥ 3 of its own packets
  came back on the old one (arrival order), the outlier is dropped and nothing is offset.
  `[PTV-LAYERA] the jump on stream N was K corrupt packet(s) … outlier dropped, no offset`.
- **B2, audio glue (< 80 ms):** a −64 ms audio label (one corrupt PES) was erased as a relabel; the next correct frame read
  +64 ms and was padded as a GAP → audio 64 ms late for good. Now a forward step matching a recent backward erase (its
  return leg, ± one lost frame, within 5 s) undoes the erase — the mirror of the existing pad round-trip cancel.
  `[PTV-AGLUE] … returns the −N ms relabel … erase undone, no pad`. Residual (documented): a return merged into a larger
  loss is not matched (indistinguishable from a real relabel + a real gap; erasing that would reopen the 0.9.16.4
  audio-early class) — seed 4 keeps +64 ms (audio late, within lip-sync tolerance).

Real splices are untouched: TruBLU capture replay (2 unflagged splices +513.9 s / −393.8 s, 7 min) — every LAYERA and
absorber decision byte-identical to pre9.1, the new rules never fired.

Gate (local, frozen copy, 30 runs): the pre9.1 set (two mid-GOP outages ± AC-3, gap/stop/kill_return, psi_only, stop_20,
bursty, clean, corrupt_resume, bwdif + clock + bars) PASS or unchanged; sync_bitflip_100 seeds 1/2/3/5 + AC-3 PASS (were:
−200 ms, +64 ms, content DEAD, PASS), seed 4 the documented +64 ms residual; loss 1/10 % lip sync PASS. Pre-existing and
identical on pre9.1 (A/B): sync_flapping −192/−478 ms (T-075), PCR 600–640 ms on flapping / fwd_pts_jump, the known
onset pauses; reshaped_return exits 4 by design.

## 2.0.0-pre9.1 — bars are the default hold picture

- Owner 2026-10-05: no-signal bars replace black on every channel. `-hold` now defaults to `bars` (frozen picture for
  `-freeze_max`, 30 s, then EBU 75/0/75/0 bars, shifting, for the rest of the outage); `-hold freeze` keeps the pre9
  default (frozen, then black), `-hold black` / `slate:<image>` unchanged. Mosaics are unaffected (their dead-cell slate
  is separate). Without a rendered picture (graph stalled, hw decode, `PTV_NO_HOLD_RENDER=1`) the fallback stays black.
- `-freeze_max` default 30 s → **5 s** (owner 2026-10-05): the hold starts ~4.3 s after video stops (stall threshold),
  so bars are on screen ~9 s into an outage — in line with common broadcast-encoder input-loss practice (a short
  repeat to bridge a glitch, then an obvious "offline" picture within ~10 s). Short dropouts below the stall threshold
  never hold. Per channel: `SV_FREEZE_MAX` / `-freeze_max`.

Gate (local, frozen copy, DEFAULT options = bars after 5 s): sync_gap2_10 / sync_ac3_gap2_10 (mid-GOP), sync_gap_20,
sync_ac3_gap_20, sync_kill_return_20, stop_20, psi_only, clean PASS or unchanged (the ~330 ms onset pause); bwdif +
drawtext clock, two mid-GOP outages with copied AC-3: PASS, lip sync ±25 ms on AAC and AC-3; bars on every outage.

## 2.0.0-pre9 — the hold picture is rendered through the filter graph: live clock overlay, no-signal bars (T-078, T-079)

- **The hold picture now goes through the filter graph once per house tick** (`fftools/ptvencoder_hold.c`). Before,
  a hold repeated the last FILTERED frame downstream of the graph, so per-frame filters stopped: the SV_TIMESTAMP
  `drawtext %{localtime}` clock (test channels) froze for the whole outage (owner, GB_News 2026-10-05). The decode
  thread, idle on the empty video_q while input 0 holds, now feeds the held DECODED frame (during `-freeze_max`), then
  the no-signal picture, into the graph; the frames leave the graph into one slot per rung and the output thread shows
  the newest in place of its repeat, with the held frame's timing — house_skew, the sensors and the audio fill still see
  an ordinary repeat. Every rung gets the picture scaled like content, on the CUDA path too. Frames a temporal filter
  (bwdif) still holds at the rejoin carry a marker (`AVFrame.opaque`) and are dropped, never emitted as content. The
  pre9 repeat / black stays the fallback when no rendered picture is fresh (1 s): graph stalled, hw decode, mosaic,
  `PTV_NO_HOLD_RENDER=1`. Rendering pauses 0.5 s after every real decoded frame: at a rejoin the hold lasts until the
  master shows a fresh frame, and a picture pushed between real frames carried the real frame bwdif delays by one into
  the hold slot instead of frame_q — the hold never ended (caught by the local gate: bwdif + two mid-GOP outages,
  STALLED 97.5 s; `bwdif_cuda` on GB_News / Cinestar has the same one-frame delay). Known: the clock still stops for
  the ~4 s before STALLED is declared.
- **`-hold bars`**: frozen frame for `-freeze_max`, then EBU 75/0/75/0 colour bars (every bar incl. white at 75 % —
  no full white; owner 2026-10-05) for the whole outage; **`-hold slate:<image>`**: the same with a still image
  (PNG/JPEG, scaled to the source size). Built in yuv444p in the source's matrix and range (BT.709 above 576 lines,
  else BT.601, unless the stream says otherwise) and converted to the decoded format, so the graph never reconfigures.
  OLED / plasma: the whole picture moves 4 px once per **`-bars_shift`** (default 60 s, 0 = off) around 8 positions;
  **`-bars_dim_after <dur>`** (default off) drops the bars to 50 %. Audio stays silence. `-hold freeze` (default) and
  `-hold black` keep their meaning (now with the clock live over black too). Wrapper: `SV_HOLD=bars` already passes
  through (`-hold "$SV_HOLD"`).
- One `[PTV-SRC] in0 hold: N pictures rendered through the filter graph` line per hold.

Gate (local, frozen copy): the pre8.5 set on default options (two mid-GOP outages ± copied AC-3, gap_10/20, stop_10,
kill_return_20, psi_only, stop_20, bursty, clean) PASS or unchanged (the known ~330 ms onset pause); with bwdif +
drawtext clock + `-hold bars -freeze_max 5s`: sync_ac3_gap2_10 (the case the 0.5 s render pause fixed), gap_20,
stop_10, kill_return_20 lip sync ±25 ms. Pictures: clock ticks over the frozen frame, the bars and the slate (contact
sheets); bar luma at 75 % 180/162/131/112/84/65/35/16 and at 50 % 126/113/93/80/61/49/28/16 = EBU (BT.601, limited).
Pre-existing, unchanged by pre9 (A/B, 3 runs each: pre9 1/3, pre9 + PTV_NO_HOLD_RENDER 1/3, pre8.5 1/3): after a NEW
DOMAIN return with a copied AC-3 track the AAC track sometimes lands +96..147 ms late (one backward RELABEL erase at
the resume; sync_ac3_kill_return_20) — T-082.

## 2.0.0-pre8.5 — copied AC-3 and the mid-GOP rejoin (two-outage fixture)

The pre8.4 two-outage fixture with a copied AC-3 track and a mid-GOP cut (`T056_GAP_AT_MS=20500 ./fixture.sh
sync_ac3_gap2_10`, also failing on pre8.3) showed four gaps, each localized with a temporary trace:
- **A frame without a pts broke the rejoin.** After a mid-GOP cut the decoder can output one frame with no timestamp
  (`corrupt=`), and it was the first fresh frame after the hold. It overwrote the clock's "previous fresh frame" time,
  so the post-gap content jump (21.78 → 32.42 s) was never seen — `g_src_jump_wc` stayed 0 and the LIVE LOSS audio
  release ran into its 4 s cap (the video then waited at the delivery gate: 1.7 + 1.9 s dark wire). And `rejoin_map()`
  returned on that pts-less frame before recording the hold, so the map was never armed: the house jumped +2.24 s
  (one PCR jump). Now a pts-less frame neither replaces the jump reference nor stops the hold from arming the map.
- **The rejoin class was lost when the hold ended between its two packets** (the class is taken on the 2nd post-gap
  video packet): a pending classification now completes.
- **Copied AC-3 met the stale house_skew** (a 10 s PTS hole = the content jump, at every outage): parked copies were
  released at "a fresh frame since parking" — the rule pre8.1 replaced for transcoded audio. A copy that was filled
  through a hold now waits for the same evidence (`ptv_rj_settled()`, shared by both paths); a copy that only paused
  with video flowing keeps the fresh-frame rule; 4 s cap.
- Result on that fixture: no wire gaps, no PCR jump, copied AC-3 hole 56 ms, both outages mapped, audio held
  0.67 / 0.56 s, lip sync ±25 ms on AAC and AC-3.

Gate (local, frozen copy): sync_ac3_gap2_10 / sync_gap2_10 / sync_gap_10 / sync_ac3_gap_10 (mid-GOP) PASS;
sync_ac3_gap_20 / sync_ac3_kill_return_20 / sync_gap_20 / sync_stop_10 / sync_kill_return_20 lip sync ±25 ms on every
ruler; psi_only, stop_20, bursty, clean PASS. Unchanged known items: the ~330 ms onset pause (sync_gap_20), the 0.7 s
NBS onset (sync_audio_gap), copied AC-3 −40 ms after a BURST (sync_ac3_stop_10), psi_only's 3 s silence (T-076).

## 2.0.0-pre8.4 — the rejoin buffer works on every outage, not only the first

- **Fixed: from a channel's SECOND outage on, the program audio came back late** — silence after the picture returned
  for about the outage length (canary NTD 2026-10-05, watched by the owner: 10 s outage → audio ~12 s late, 90 s outage
  → ~2 min of silence and the audio queue self-shed 2704 packets before the track recovered on its own; A/V in sync
  afterwards, oracle +1 ms). The pre8.1 rejoin buffer's 4 s cap timed from `rj_t0`, the start of the FIRST buffering,
  which was never reset: on the next outage the cap read "held > 4 s" and released at once, so post-gap audio met the
  stale house_skew again (the pre6/pre8.1 race: `[PTV-ASTEP] +13673 ms` / `+93343 ms`, no "frames held" line). Every
  fixture and every earlier canary drop had one outage per process. `rj_t0` is now reset at each release and at the
  start of each fill.
- Harness: `gap2_N` / `sync_gap2_N` (two outages of N s, 30 s apart; `T056_GAP_AT_MS` moves the first cut —
  `T056_GAP_AT_MS=20500 ./fixture.sh sync_gap2_10` reproduces it: pre8.3 9 s MOVING SILENT after the 2nd return,
  pre8.4 none).

Gate (local, frozen copy): two mid-GOP outages — pre8.3 9 s MOVING SILENT after the 2nd return, pre8.4 none, lip sync
±25 ms; sync_gap_20 / sync_kill_return_20 / sync_stop_10 / sync_ac3_gap_20 / the mid-GOP repro lip sync ±25 ms, no
post-return silence; clean PASS. Found on the way, PRE-EXISTING (identical on pre8.3), open for pre8.5: with a copied
AC-3 track and a mid-GOP cut the 1st outage's buffer runs into the 4 s cap (1.7 + 1.9 s dark wire, one PCR jump) and the
2nd outage leaves a 10 s PTS hole on the copied AC-3 (`T056_GAP_AT_MS=20500 ./fixture.sh sync_ac3_gap2_10`).

## 2.0.0-pre8.3 — the rejoin map keyed 1 s below the deciding frame (canary GB_News +2.32 s PTS jump)

- **Fixed: on an interlaced source the rejoin map could be cancelled by one frame, jumping the output video PTS forward**
  (GB_News on live-transcoder, 45 s outage: +2.24 s on pre8.1, +2.32 s on pre8.2; audio padded the same, so A/V stayed
  aligned — a ~2 s glitch and extra silence at the return). Localized with pre8.2's `[PTV-RJTRACE]` on the canary
  (2026-10-05): the map was decided on the decoder's frame at src 86480.688 (from = that src, offset 2.56 s); the clock's
  NEXT frame — after hwupload + bwdif_cuda, the 1080i path — carried src 86480.668, 20 ms below the key, so it got the
  old offset (0), landed 2.56 s ahead, and the monotonic house jumped +2.32 s onto it; every later frame was mapped but
  could no longer pull the house back (house_skew ≈ 0 afterwards instead of −2.5 s). Progressive channels (Fashion,
  TruBLU) never showed it; the CPU bwdif in the fixture does not produce the early stamp (not reproducible locally). The
  key now sits 1 s below the deciding frame: content from before the gap is at least the outage (>= the 3 s stall
  threshold) below it, and frames below the key keep the previous offset as before.

Gate (local, frozen copy): sync_gap_20 / sync_kill_return_20 / sync_stop_10 / sync_ac3_gap_20 lip sync ±25 ms, no
post-return silence; stop_20, clean PASS; the mid-GOP canary repro PASS; GB_News source capture + bwdif + loudnorm 45 s
outage: key 1 s below, pre-gap tail frames unmapped, no video PTS step. Box verification = drop test B on GB_News.

## 2.0.0-pre8.2 — rejoin trace for the canary GB_News PTS jump (diagnostics only)

No behaviour change. The pre8.1 canary drop tests (live-transcoder 2026-10-04,
`test-results/t056-canary-drops-pre81-20261004/REPORT.md`) confirmed the audio fix on all three channels, but GB_News
(B: 45 s outage, LOST → reopen) jumped its output video PTS +2.24 s at the rejoin: house_skew read +40 ms afterwards
(A/C/pre7-B: about −2.1 s), i.e. the clock emitted the post-gap frames at their RAW position — the rejoin map was logged
("content 2.40 s ahead … mapped") but did not take effect, and the map decision came 0.9 s after the keyframe resume
(0.04 s everywhere else). Audio padded the same +2.24 s, so A/V stayed aligned (external oracle on source + output
captures: introduced −44 ms); viewers got a ~2 s glitch and 1.5–2.2 s of extra silence. Not reproduced locally —
neither on the fixture media nor on a 190 s capture of the GB_News source (open GOP, 5 leading frames per GOP) with the
fleet loudnorm chain and a LOST → reopen; the leading B-frames decode in display order and every frame carries the
offset there (so keying the map lower, the first idea, would not have changed B).
- **`[PTV-RJTRACE]`** under `PTV_DIAG` (on on the canary boxes): the first 16 frames the rejoin map examines per hold
  (`dec src pict key pos next lead vs h0 holding`) and the first 16 master emits after each rejoin (`out src fresh content
  last vpts rj_off from h0 vskip`) — which side drops the offset, and why the decision was late.
- Harness (`test-scripts/t056/`): `T056_AF` (the -af chain; the fleet's loudnorm adds ~2–3 s of video delivery hold,
  which reproduces the ~1.5 s onset pause and the post-rejoin ~0.3 s pauses seen on the box) and `T056_RATE` (sender
  bitrate for a captured source in `T056_MEDIA`).

## 2.0.0-pre8.1 — program audio survives the rejoin (canary drop tests A/B)

- **Fixed: after an outage the program audio was replaced by silence for about the outage length** (live-transcoder
  2026-10-04, SRT bridge stopped: Fashion ~13 s, GB_News ~48 s → ~47 s of silence after the source returned; video,
  PTS and lip sync were fine). The pre6 fix released real audio at "a fresh frame since the fill began", which the
  canary showed is not the post-gap content: the fill can start while the frame queue still drains, and the first fresh
  frame after a hold can be a pre-gap PES tail while the post-gap frames are dropped until the next IDR. Fed with the
  stale house_skew, a LIVE LOSS rejoin counted the hole twice at the door (aresample padded it, then dropped it at the
  snap). Real frames that arrive during a hold fill are now **buffered** (up to 256, the fill keeps running) and
  released by rejoin class (buffer 1024 frames ≈ 21 s at 48 kHz: a BURST's catch-up — 10 s of audio decoded in 10 ms —
  overflowed 256 and was released early, one tick off): BURST at once, LIVE LOSS when the master shows a fresh frame whose source pts jumped
  (> 0.5 s), NEW DOMAIN at that jump or 200 ms after the rejoin (LAYERA re-bases it, no snap), a fill without an input
  loss at the first fresh frame after the last fill quantum; 4 s cap. Log: `[PTV-SRC] aN(inM) N frames held X s for the
  post-rejoin mapping`.
- While a track buffers, the clock keeps sending it hold-fill sentinels (the input is already LIVE) and each sentinel
  re-checks the release: a post-gap burst is often buffered whole before the video shows the jump, and waiting for the
  next real frame (265 ms later in sync_gap_20) held video at the delivery gate — a 0.32 s dark wire at the rejoin.
- Local repro of the canary race: a mid-GOP cut without a reopen, `T056_GAP_AT_MS=20500 ./fixture.sh sync_gap_10`
  (pre8: 9 s MOVING SILENT after the return, +10 s door step).

Gate (local, frozen copy of this build): the mid-GOP repro PASS (no silence after the return, lip sync ±25 ms);
sync_gap_20 / sync_kill_return_20 / sync_stop_10 / sync_ac3_gap_20 lip sync ±25 ms on every ruler, no post-return
silence, no rejoin wire pause (only the known ~330 ms onset pause, T-077); stop_20 live share 1.0 after the return (pre6:
6 s of silence after the 20 s catch-up, T-076 — the 960-frame BURST now meets its house_skew); copied AC-3 PTS hole after
a LIVE LOSS 64 ms (pre6: 1.47 s); gap_300, psi_only, sync_audio_gap, bursty, clean as pre8. Still open: copied AC-3 −40 ms
for a few s after a BURST (sync_ac3_stop_10, pre-existing); a BURST longer than ~21 s overflows the buffer and is released
early (one tick, not silence).

## 2.0.0-pre8 — afill= and log-volume check (T-056 §5.1/§15)

- **`afill=` on the stats line** (spec §5.1), shown only while some track is being filled: the current silence-fill run
  per track — `aN` = transcoded track N (hold fill, or the NBS fill for packets absent 2 s with video flowing), `cN` =
  copied AC-3/E-AC-3 at input stream N. Example during a 20 s outage: `afill=a0:8.8,c2:9.0`. The log legend now also
  documents `src=` / `hold=` (missing since pre3) and `afill=`.
- **Log rate limits: none needed (measured).** Fleet read-only scan of sync_check's 256 KB window
  (`test-results/t056-pre8-log-window-20261004.md`): only PTV_DIAG diagnostics (canary mosaics, NOCTOCODE) and the
  dead-source restart loop (which 2.0 removes) shorten it, and those still keep >= 12 stats lines; 2.0's own event lines
  are 1/min reminders and >= 3 s fill lines (busiest local fixture 165 B/s vs a ~640 B/s budget). sync_check's
  src_state_probe was widened to the same 256 KB tail (transcoder 594ba4d).

Gate (local): sync_ac3_gap_20 PASS with afill= growing on a0 and c2 through the hold, both lip-sync rulers ±25 ms;
sync_audio_gap afill= a0 during the dropout, lip sync PASS; clean PASS with no afill=.

## 2.0.0-pre7 — fleet switch: fallback start support + waiting heartbeat (T-056 §4/§15)

- **`-fallback_rebind <dur>`**: for the wrapper's fallback start (its probe failed: source dead at start, or video
  without a size yet, so it started us with a minimal plan). Once the input has been continuously LIVE this long (a
  hold resets the count) ptvencoder exits 5 once: supervisord restarts ptvencoder.sh, which probes the now-live source
  and starts the full plan (CC, -max_res trim, every audio track, -r). Exits like the reshaped-source path.
  `[PTV-SRC] in0 live for N s under the fallback start → exiting 5 …`.
- **`src=waiting` heartbeat**: while a single input waits for its source at start there was no stats line, so
  sync_check could not tell a channel waiting on purpose from a wedged one. Every -stats_period while acquiring:
  `frame=    0 fps=0.0 src=waiting hold=N` (printed from the I/O interrupt callback during the blocking open, and
  between attempts).
- Fleet side (transcoder repo, branch `t056-pre7`): ptvencoder.sh fallback start (`SV_FALLBACK_START`, default true;
  a 1.x binary gets the old command), `SV_LOST_AFTER` (read timeout = -lost_after, default 30 s), `SV_HOLD`,
  `SV_FREEZE_MAX`, `SV_START_ON`; sync_check reads `src=` and alerts instead of restarting a channel whose source is
  gone (T-006). MET watchdog change note for Alen: `analysis/t056-met-watchdog-change-T067.md` (T-067).

Gate (local): dead_start PASS with the heartbeat every stats period while waiting; clean + `-fallback_rebind 20s` →
exit 5 at 22.6 s (20 s after output start); gap_20 + `-fallback_rebind 30s` → the hold resets the count, exit 5 30 s
after the rejoin; gap_20 PASS. sync_check's probe reads these logs as `HOLD waiting 25` / `HOLD stalled 11` / `LIVE`.
Wrapper: stubbed end-to-end runs (bash 5) — dead and no-size probes start ptvencoder with the minimal plan +
`-fallback_rebind 60s`, a live probe builds today's plan, a 1.x binary and `SV_FALLBACK_START=false` keep the old exit 2.

## 2.0.0-pre6.1 — no output PTS jump at a rejoin (T-077)

Measured cause: as the frame queue drains at the start of a real outage, WUCR's rate servo hits its clamp
(`wucr_rho=-300000ppm`, output 20.3 fps for ~4 s before STALLED) — the house clock falls ~1.4 s behind wall time. At a
LIVE LOSS rejoin the returning content is that far AHEAD of the house, and the output snapped forward to it: video
PCR/PTS jumped +1.4 s, a copied AC-3 track got a 1.47 s PTS hole, AAC a +1.5 s aresample hard compensation.
- **Rejoin map**: during a hold (and 2 s after it, so a pre-gap PES-tail frame does not use the decision up), the decode
  thread maps the first frame whose content lies more than a tick ahead of the master's next house tick onto that tick:
  a src-keyed two-tier offset (the vskip pattern) read by `content_index()`, so every rung, the CC emitter and the
  sensors agree. `house_skew` is published against RAW content (it becomes −lead), so transcoded audio (door) and
  copies (demux_pass) follow without a step. Content BEHIND the house (BURST) is untouched. Once per hold.
  `[PTV-SRC] in0 rejoin: content X s ahead of the house — mapped onto it`; `PTV_NO_REJOIN_MAP=1` reverts.

Gate (local, same numbers): sync_ac3_gap_20 PCR jump +1.4 s → none, copied AC-3 hole 1.47 s → 0.064 s, AAC door step
+1.5 s → +0.3 s, both lip-sync rulers ±25 ms, full PASS; sync_gap_20, sync_kill_return_20 lip sync PASS, no PCR jump;
sync_stop_10 (BURST), bursty, clean, gap_300 full PASS. Unchanged and open: the ~330 ms wire pause ~1 s into some outages
(pre-existing, unlocalized), copied AC-3 −40 ms after a BURST rejoin, flapping (no holds there, so the map never acts;
RESYNC's −304 ms step on the biased sensor fires in some runs = T-075).

## 2.0.0-pre6 — fill while the source is gone (T-056 §5.1/§5.2)

The output keeps sound and picture through a source hold, and audio comes back with the video after any outage.
- **Transcoded audio fill**: while video only repeats (no fresh frame for 120 ms, or input 0 holds) every transcoded
  track that is itself silent (no frame for max(150 ms, 3 x its arrival cadence)) gets silence from the master
  output thread (the demux is blocked in its read). The silence is stamped AT the graph door riding house_skew (raw
  labels untouched), so audio's output position stays on the held video: a LIVE LOSS rejoin (labels +W, house_skew
  back to ~0) lands where the fill ended, a BURST rejoin continues it. The wall-evidence pad hardcap is credited with
  what the fill covered. `[PTV-SRC] aN hold fill …` (fills of 3 s or more).
- **Stale house_skew at a rejoin (also a 1.2.x/pre5 bug)**: post-gap audio reached the graph door before video
  published the post-rejoin house_skew, so a LIVE LOSS counted the hole twice (labels +W and house_skew +W) —
  aresample padded ~W and dropped it again: ~18 s of program audio replaced by silence after a 20 s outage. The first
  real frame after a fill now waits (bounded 3 s) for the first fresh video frame since the fill began. Copies: a
  dense copied audio stream resuming after >= 300 ms of silence is parked (demux keeps reading) until that frame —
  stamped earlier, its packets sat 18.6 s ahead in the delivery gate until its queue overflowed: ~18.6 s of real
  copied AC-3 lost after a 20 s outage.
- **Audio absent while video flows** (D24/D25): a transcoded track whose packets stop for 2 s during a gap-free video
  run gets the NBS silence fill, now default-on (was corrupt-discard only, opt-in).
- **Copied AC-3 / E-AC-3** (D17): one silent frame of the stream's own codec, layout and bitrate is encoded at bind and
  replayed by the master on the same ride-house_skew rule (never beyond the video front plus its lead); at hand-back
  real packets below the end of the silence are dropped. Other copied codecs stay empty while absent.
  `[PTV-SRC] copy #N (ac3) hold fill …`.
- **`-hold freeze|black`, `-freeze_max <dur|inf>`** (default freeze, 30 s): after -freeze_max of a hold (or from the
  first held tick with -hold black) the frozen frame is replaced by black — a black DUP with the held frame's props and
  content pts (house_skew, sensors and fills see an ordinary repeat); hw frames are filled in their sw_format and
  uploaded. `[PTV-SRC] in0 held picture → black (…)`.
- `PTV_NO_SRC_FILL=1` turns all source fill off (pre5 behaviour).

Gate (local fixtures, VideoToolbox, unwrapped ruler, new audio-PID PTS-continuity check): gap_300 (real 300 s
outage) PASS — frozen 32 s, black 266 s, silence, live 0.1 s after the source, audio PID continuous (pre5: audio lost
for good); sync_gap_20 / sync_stop_10 / sync_kill_return_20 lip sync ±25 ms, no silence after the return (pre5: 18 s);
sync_stop_10, sync_kill_return_20, kill_return_20 full PASS incl. wire; sync_ac3_gap/stop/kill_return lip sync ±25 ms on
AAC and on the copied AC-3, AC-3 PID filled through the hold (583–600 silent frames, 0 hand-back drops); sync_audio_gap
silence through a 10 s audio-only dropout, lip sync PASS; psi_only black after 30 s with its real audio kept; -hold black
and -freeze_max 5 as specified; bursty and clean PASS. Wire: the 1.5–5.7 s dark wire of every hold is gone; flapping A/B
(PTV_NO_SRC_FILL=1): 14 gaps up to 5.8 s → 7 up to 0.57 s.
Open: a LIVE LOSS rejoin still jumps the output PTS forward by the lost cushion (~1.4 s; video, and a 1.47 s hole on a
copied track; AAC pads it) — needs a non-blocking re-prime (T-077); copied AC-3 one tick (−40 ms) early for ~10 s after a
BURST rejoin (pre-existing, tick-stepped house_skew); a ~330 ms wire pause ~1 s into some outages (pre-existing,
unlocalized); a 0.7 s dark wire at the start of an audio-only dropout (the agreed 2 s trigger); flapping −192 ms + PCR
intervals up to 600 ms (pre-existing, unchanged by fill — T-075); `afill=` stats token not yet (pre8); the hw (CUDA)
black path is untested locally.

## 2.0.0-pre5 — single-input reopen (T-056 §3, LOST)

A single live network input now survives losing its source instead of ending the run (1.2.x exits rc=0 at
the read timeout, so supervisord respawned it — 199 exits/h on a dead source).
- **Reopen**: the mosaic reopen (`demux_reopen_once`) now also serves a single live udp/rtp/srt input. On a
  read failure: `[PTV-SRC] in0 LOST: <reason> (no video for N s, K flushed PES tails dropped) — reopening`,
  retry with `-reopen_backoff`, then `[PTV-SRC] in0 LOST → reopened after N s (attempt #k)`.
- **udp/rtp attempts are the wait**: such an open only listens, for the whole read timeout, so a failed attempt
  already waited; the backoff is not slept on top (keeps 1 s between attempt starts). Measured: with the
  1–30 s backoff slept after each 15 s attempt, stop_300 rejoined 19 s after the source came back. The same
  rule applies to the start-up wait (pre2 `input_acquire`) while no data arrives. srt keeps the backoff.
- **Reshaped source exits 4**: a reopened source must match the stream count and types (mosaic rule) and, for
  single input, also every stream's PID, language, and the video codec and size. On a mismatch:
  `[PTV-SRC] in0 came back RESHAPED …`, exit 4 — the wrapper re-probes and builds the new plan (in-process
  re-binding is 2.1). (3 is the wrapper's duplicate refusal.)
- **No-video watchdogs**: an I/O interrupt callback ends a blocked read when no video packet was read for
  `-lost_after` (a PSI-only mux keeps bytes flowing, so the read timeout never fires); video gone for
  2 x `-lost_after` while audio keeps flowing also forces a reopen.
- **Flushed PES tails dropped**: when a read fails, mpegts hands back its pending PES (one per call) before the
  error, with `pb->error` already set. These pre-gap tails arrived a read timeout late and were classified as
  a BURST rejoin — the BANK escalated to its 12 s ceiling on a plain outage. Dropped when a reopen follows.
- **Fix (mosaic reopen too)**: the reopen validated against the LIVE stream count, so after one corrupt PID
  (a late-born stream, T-064) a clean source never matched again and the slot retried forever; it now
  validates against the layout at open.
- `PTV_NO_REOPEN=1`: single input ends the run on a lost source again (1.2.x).

Gate (local fixtures, 15 s read timeout): stop_20, gap_20, kill_return_20, psi_only, stop_300 survive through a
reopen (1.2.2: rc=0 exit, or audio lost for good on psi_only); rejoin classes after the reopen BURST / LIVE
LOSS / NEW DOMAIN as expected; reshaped_return exits 4; sync_gap_20 and sync_kill_return_20 within ±25 ms
(unwrapped ruler); clean and bursty PASS; dead_start LIVE 0.1 s after the source appears. Still failing: wire
gaps during the hold (pre6 fill). **pre5 must not ship without pre6 — a hold over 120 s loses audio after the
rejoin** (gap_300, a real 300 s outage): video resumes 0.1 s after the source (house_skew carried the hole, then
snaps to 0 = one output PCR jump), but audio emitted nothing during the hold, so its whole +300 s hole is still
open; padding it would burst 300 s of silence, the 120 s wall-evidence hardcap folds it instead → audio 300 s
early, never delivered. 1.2.x never reached this (a lost input ended the run at the read timeout). pre6's hold
fill keeps audio's output position moving through the hold, so only the uncovered seconds remain; gap_300 is a
pre6 gate. Open (T-076):
our own audio queue sheds after a reopen — psi_only shows ~4 s of 1–2 s silent windows after video returns,
stop_20 6.6 s of silence after a 20 s catch-up burst (beyond the 12 s BANK ceiling; tsp regulate artifact).

## 2.0.0-pre4 (in progress) — act on a source hold (T-056 §3/§5.5)

**pre4c, PES-tail wall-gap carry (2026-10-04) — fixes the LIVE LOSS +10 s desync, a 1.2.x bug.** The pre4a
lip-sync baseline (unwrapped marker ruler, `test-results/t056-pre4a-lipsync-baseline-20261003.md`) showed
1.2.x leaving a channel audio-late by the whole outage (+10.000 s, permanent) after a real outage shorter
than the read timeout, depending only on where the cut fell; RESYNC then over-corrected to ~441 ms
audio-early. Cause: lavf completes an unbounded (video) PES only when the next one starts, and a cut that
splits a bounded (audio) PES is completed by the first post-gap bytes — so the first packet out after the
gap is the pre-gap TAIL, carrying the wall gap but no content jump, and the jump arrives one packet later
with a ~1-frame wall gap. The pre24 wall-evidence rule then saw a "flowing" jump on that stream and LAYERA
erased its hole while the other stream was padded. Now the packet right after a gapped packet inherits that
gap for the wall-evidence test, per dense stream (`pkt_wall_gap_us` only; cadence unchanged).
`PTV_NO_PESTAIL=1` reverts. Also: `house_skew` keeps growing through a hold (pre4b froze it; a BURST rejoin
then went 6 s audio-early because post-gap audio read the stale value — measurement overrules the review).

Gate (local, sync fixtures, unwrapped ruler, ±25 ms of the pre-event baseline both 0–10 s and 30–60 s after
resume): sync_gap_10 at cuts 20.760 s (+10 000 ms before, `PTV_NO_PESTAIL=1` reproduces it), 20.120 s and
20.000 s — PASS; sync_stop_10 (BURST), sync_kill_return (NEW DOMAIN), sync_clean — PASS. Open: sync_flapping
(2 s gaps every 2 s, below stall_min) ends −192 ms after mixed LAYERA flushes, then RESYNC fires on the biased
post-gap sensor (R −482 ms) → −674 ms (T-075).

**pre4b, engine freeze + accounting (2026-10-03):** while input 0 is STALLED (single input):
- the sync engines that gate on `rscorr_event_active` (corrector, RESYNC, RECANCHOR) see "source hold",
  then "recent rejoin" for one quiet window after STALLED → LIVE;
- WUCR ρ = 0 (nominal pacing; no REPRIME, which would run the house at 0.77x then 1.5 % slow for as long
  as the source is gone);
- `house_skew` is not written and the residual sensor re-seeds at the first post-hold frame;
- a frame-queue starvation episode that is a hold (or ends within 2 s of the rejoin) does not GROW the
  adaptive cushion;
- the hold's video arrival gap counts toward [PTV-BURSTY]/AUTO-BANK only if its rejoin class is BURST
  (decided on the 2nd post-gap packet; the gap waits for it): an outage no longer banks up to 12 s of
  latency for hours.
`PTV_HOLD_OBSERVE=1` = the pre3 observe-only behaviour; `PTV_NO_HOLD=1` = no watch at all.

Gate (local, x264, A/B vs `PTV_HOLD_OBSERVE=1`): bursty still banks (target 9.0 s both); stop_10 (BURST)
banks to the 12 s ceiling both; gap_10 (LIVE LOSS) no bank (observe: bank 7.8 s); kill_return and clean
unchanged.

## 2.0.0-pre3 (2026-10-03) — source-state watch, OBSERVE-ONLY (T-056 §3/§5.4)

Single live input. No behaviour change: logs and stats only, so the canary can show the detector's
false-positive rate (bursty channels must never show `src=stalled`) before pre4 acts on it.

- **STALLED** (master output thread): no fresh frame, `video_q` empty and no video packet READ, all for
  max(`-stall_min`, bank target) — default 3 s (fleet measurement). Arrival is stamped at read time, before
  the LAYERA buffer (a first version used the dispatch watermark and declared a false stall while LAYERA
  held packets around a discontinuity).
- **Rejoin class** (demux thread) on the RAW 33-bit DTS (before `demux_unwrap`, which already self-rebases
  per-stream discontinuities): BURST (content contiguous), LIVE LOSS (A ≈ W), NEW DOMAIN. Classified on the
  SECOND video packet after the gap: lavf completes a video PES only when the next one starts, so the first
  packet out after a gap is the pre-gap tail frame.
- `[PTV-SRC]` lines (LIVE → STALLED, rejoin class, STALLED → LIVE, STALLED → LOST after `-lost_after`,
  reminders 1/min for 10 min then every 10 min); stats `src=live` / `src=stalled hold=<s>` at the end of
  the line. New global options `-stall_min <dur>` (3 s), `-lost_after <dur>` (30 s; pre3 observes only, the
  read timeout is unchanged until pre5). Kill switch `PTV_NO_HOLD=1`.

**Gate (local harness, sequential runs):** clean and bursty — no STALLED; stop_10 → BURST (A=+0.08 s,
W=10.2 s); gap_10 → LIVE LOSS (A=W=10.12 s); kill_return (sender restart) → NEW DOMAIN (A=−20.28 s);
flapping (2 s gaps) — no STALLED; harness verdicts otherwise identical to 1.2.2 and to `PTV_NO_HOLD=1`.
The rejoin wall gap is measured between timestamped packets only (a broken PES without PTS after a
corrupt resume had reset it): corrupt_resume and resume_clean → LIVE LOSS (A=12.9/12.1 s, W=13.6/12.8 s).

## 2.0.0-pre2 (2026-10-02) — single input waits for its source (T-056 §3/§4, wait-then-build)

A single live (udp/rtp/srt) input no longer exits when the source is dead at start or has no SPS/PPS
in the probe window. Open + probe is retried until a video stream has known geometry (width, height,
pixel format); then setup runs exactly as before, so a healthy start is unchanged (attempt #1, same
timing). Fixes the Riff_TV `video_size 0x0` exit loop on its own, and is the ptvencoder half of the
dead-at-start fix (the wrapper half — launching without a successful probe — is pre7).

- `[PTV-SRC] in0 WAITING` (no data) / `PROBING` (packets, no video geometry yet) on every transition,
  then once a minute for 10 minutes and every 10 minutes after; `[PTV-SRC] in0 LIVE: video … (after N s,
  attempt #K)` when accepted, also on a normal start.
- New global options: `-start_on video` (the only value in 2.0.0; `any|all|now` are rejected with a
  "comes in 2.1" message), `-wait_input <dur|inf>` (default inf: give up with exit 1 after that long),
  `-reopen_backoff <list>` (default `1,2,5,10,30` s, the last repeats).
- Packets flowing but no usable video for 300 s (PROBING, the NOVIDEO bound) → exit 1, so a source that
  can never be decoded is not held silently forever.
- Mosaics and file inputs are unchanged (parallel open, exit on failure).

**Gate (local, VideoToolbox/x264):** healthy start = attempt #1, output identical in shape; dead source,
sender started at +25 s → WAITING then LIVE after 33.5 s, output produced; first 10 s without SPS/PPS
(NAL types rewritten at the TS level, so the probe sees 0x0 like Riff_TV) → 1.2.2 exits 1 with
`unspecified size` and no output, 2.0.0-pre2 PROBING then LIVE after 11.1 s; `-wait_input 8` → exit 1
after 8 s; `PTV_NO_WAIT_START=1` → 1.2.x behaviour; a looping source that never carries SPS → PROBING
reminders, then exit 1 after 308 s of PROBING.

**Kill switch:** `PTV_NO_WAIT_START=1`.

## 2.0.0-pre1 (2026-10-02) — static map 2.0: PMT on PID 100, audio-description block 4000+rank (T-068, T-056 D14/D21)

First pre of 2.0.0 (T-056 adaptive source; spec `analysis/ptvencoder-spec-adaptive-source.md`). Static-map
change only; nothing about input handling changes yet.

- **PMT PID 4096 → 100** under `-pid_plan v2` (mpegts outputs): the muxer default sat in the middle of the 4000
  block. Receivers find the PMT through the PAT. `-pid_plan v1` / `off` keep 4096; an explicit
  `-mpegts_pmt_start_pid` on the output wins and is logged.
- **Audio description → 4000 + language rank** (single input): an audio track whose SOURCE disposition is
  `visual_impaired` or `descriptions` (an AC-3/E-AC-3 VI service sets only `descriptions`) no longer shares the
  main audio identity (where it went to overflow 1916+); eng AD = 4122, spa AD = 4399. Copies keep their source
  disposition, so a copied AD stays flagged; carrying the flag onto a TRANSCODED AD track is 2.1 binder work.
  Mosaics are unchanged (slot-keyed; the wrapper never emits AD there).
- Every other PID is unchanged (Cinestar + AD fixture: identical to 1.2.2-pre1 apart from the PMT and the AD row).
- Test scripts `test-scripts/repro/cc-test*.sh` read tables on PID 100 and 4096.

**Rollback:** `-pid_plan v1` (1.2.0 layout), or `-mpegts_pmt_start_pid 4096` to keep only the old PMT PID.
## 1.2.2-pre2 (2026-10-03) — no codec probe for streams born after the open (T-073)

**Bug (found by the T-056 pre0 harness, localised 2026-10-03):** after an outage, a resume whose first
seconds carry a corrupt TS header (one flipped PID bit: audio 0x101 → 0x109) made the output freeze for
~44 s and then pad ~21 s of silence, although nothing crashed (T-064 already drops the late stream).
Cause, measured inside libavformat: mpegts auto-guesses a new stream for the unknown PID and starts a
codec probe that can never finish (three corrupt fragments ever arrive); while it is open,
`ff_read_packet` queues every packet of every stream behind it until `probesize` (5 MB) is reached —
35.1 s on a 2 Mb/s channel — so `av_read_frame` returns nothing, then the whole backlog in one second
(video_q GOP shed, a +20.97 s audio label step). Plain ffmpeg on a FILE only sees a reorder delay.
Report: `test-results/t073-corrupt-resume-20261003.md`.

**Fix:** `max_probe_packets = 1` on the input after the open probe (and after every mosaic reopen probe).
It only affects streams created after that point (lavf copies the budget at stream creation), which are
dropped by T-064 anyway; streams that exist at open keep their full probe budget.

**Gate (local harness, 150 s runs):** corrupt_resume first live window 54.1 s vs 91.6 s on 1.2.2-pre1
and 52.1 s for the resume_clean control (outage ends at 44 s); live share after the event 1.00; the T-064
`[PTV-DEMUX] … appeared after open` lines still appear (pid 0x140 video, 0x109 audio).

## 1.2.2-pre1 (2026-10-02) — hotfix: heap overflow when a stream appears mid-run (T-064)

**Bug (1.0 → 1.2.1):** the per-input-stream arrays (`wrap_off`, `wrap_last`, `wrap_wall_last`, `edit_us`,
`gap_vsnap`, `wall_cad_us`, `pkt_wall_gap_us`) are sized to the stream count at open, but lavf adds an
AVStream mid-run whenever the source PMT lists a new PID and, because mpegts sets `auto_guess` after the
header, for any unknown PID that starts a PES — one corrupt TS header after an outage is enough. The demux
thread then indexed those arrays with the new `stream_index` in `demux_unwrap` (`ptvencoder_demux.c:1666`,
`:2112-2117`): ASan heap-buffer-overflow; the plain debug build crashed 7 of 7 local runs, the victim an
invalid read in the audio-encoder worker about 1 s after the switch, preceded by fake huge `[PTV-LAYERA]`
jumps on stream 0. Same shape as T-053 (Cinestar_Premiere SIGSEGV after outage + corrupt resume) — the lead
candidate, to be confirmed against the next symbolised core.

**Fix:** the demux loop records the open-time stream count and drops packets of later-born streams before
any bookkeeping. Those streams were already routed nowhere (dispatch matches only the streams bound at
open), so the output is unchanged. One `[PTV-DEMUX] … appeared after open … ignored` line per new stream
— grep for it on the T-053 channels. Following such streams is T-056 2.1/2.2.

**Gate:** the ASan repro (`test-results/oob-stream-index-20261002/`) clean on every variant (PMT superset,
renumber, reverse, outage + renumber, PID bit flips); plain build 0 crashes on the same runs (7/7 before);
5-min Cinestar A/B against 1.2.1 from the same tree identical (PIDs, languages, per-stream packet counts on
every rung, warning classes).

## 🏁 1.2.1 (2026-10-01) — RELEASED. Content-identical to `1.2.1-pre1` (banner bump only).

**What 1.2.1 adds over 1.2.0:** T-009, the output stream plan v2 (details in the pre1 entry below):
- **Static content-keyed PID map, default ON** (`-pid_plan v2`): a track's PID depends only on its class,
  variant and language, so a source adding or dropping a track never moves another one, across restarts,
  with no state on the box. `-pid_plan v1` / `PTV_PID_PLAN=v1` keeps the 1.2.0 layout.
- **Data-copy whitelist:** only scte_35, timed_id3, smpte_2038 and smpte_klv are copied.
- **One-time relayout on deploy:** audio 300+ → 1000+/2000+, subtitles 400+ → 3000+/5000+/6000+/7000+.
  Owner 2026-10-01: no consumer maps PIDs today, so no lockstep update is needed; the static map is what
  lets the CDN start mapping them.

**Spec amended at release (owner 2026-10-01):** a hearing-impaired DVB subtitle in a mosaic is 5000 + slot,
plain is 3000 + slot — the same plain/HI split as single input, then the slot offset. This is what pre1
already did on air (Grid_2x1 slot-0 HI sub at 5000; Grid_2x2 plain subs at 3000–3003), so no code change.

**Release gate (canary, 2026-09-22 → 10-01, build N-126628):** live-transcoder 9 channels, cor-3 32,
glo-2 NOCTOCODE. 0 fatal markers attributable to the release; the v2 layout and the whitelist are live as
specified (RAV 500/1452/7122 with EPG refused, Law&Crime 1122/7122, Cinestar subs by language rank,
mosaics by slot). The one SIGSEGV on pre1 (Cinestar_Premiere 09-24) has the same stack as the 09-22 one on
1.2.0, so it predates this release (T-053). Evidence: `test-results/soak-20260927.md`.

## 1.2.1-pre1 (2026-09-17) — output stream plan v2: content-keyed static PID map + data-copy whitelist (T-009)

**Why.** Owner requirement: when a source gains or loses an audio/subtitle track, no OTHER track's
output PID may change, across restarts, with no state on the box and no per-channel setup. pre8's
plan packed each class densely from a base, so adding `ara` to a `deu`,`eng` channel shifted both.
Fleet census 2026-09-17 (live-transcoder, cor-3, glo-2) + the NOCTOCODE pattern (AI subtitle
languages appear and disappear) made this concrete.

- **`-pid_plan v2` (DEFAULT): PID = block(class, variant) + rank(language).** Identity is (class,
  variant, language) — never source PID, source order, codec or the other tracks. Blocks: video 200
  (PCR); data 500+ by codec (scte_35 500, timed_id3 501, smpte_2038 502, smpte_klv 503); audio ≤2ch
  1000+, audio >2ch 2000+; DVB subtitle 3000+, DVB hearing-impaired 5000+, source teletext 6000+,
  CC→teletext 7000+ (4000s skipped: PMT 4096). Rank = position in a FROZEN copy of lavf's 484-entry
  ISO 639-2/B list (`fftools/ptvencoder_lang.h`, generated once, never regenerated); 639-2/T and
  two-letter spellings fold onto the /B code (deu=ger 149, mkd=mac 261), deprecated scc/scr onto
  srp/hrv, absent tag = und (452), multi-language teletext keys on its first entry. Offsets 484–499
  reserved for appended ISO additions, 500–915 private-use qaa..qpz, 916–979 overflow (malformed
  tags, same-identity duplicates — the one place a PID can still move, said on the log row).
  Examples: eng audio 1122 fleet-wide; Cinestar subs hrv 3180 / slv 3384 / mkd 3261 / srp 3402; AC-3
  5.1 eng 2122; CC→teletext spa 7399. Variant defines identity, codec does not.
- **Multiview: the slot is the identity** — audio 1000+slot, DVB sub 3000+slot, source teletext
  6000+slot, CC→teletext 7000+slot (slot = input index). The driver's `mva..mvd` relabels are wire
  tags only; changing `SV_MULTIVIEW_CODES` moves nothing.
- **`-pid_plan v1[,<class>=<base>,...]`** keeps the 1.2.0 packed plan (rollback / consumers not yet
  updated); the old base-only syntax and an existing `PTV_PID_PLAN=video=…` env mean v1. `off` = legacy.
  `PTV_PID_PLAN` env still wins over the flag; no `ptvencoder.sh` change needed.
- **Data-copy WHITELIST** (generalises pre4's EIT refusal): copy a data stream only if mpegtsenc can
  signal it in the PMT — scte_35, timed_id3, smpte_2038, smpte_klv. epg / bin_data / unknown are
  refused (INFO; WARNING when mapped explicitly) so no anonymous private PID can stall downstream
  probers again. `PTV_ALLOW_DATA_COPY=all|<codec,...>` (and the old `PTV_ALLOW_EPG_COPY=1`) restore.
- **One-time relayout on deploy:** audio 300+→1000+/2000+, subs 400+→3000+/5000+/6000+/7000+; video
  and data unchanged. Consumers keyed on the 1.2.0 PIDs update in lockstep (T-049), or run
  `PTV_PID_PLAN=v1` per channel until they can.
- Local fixture matrix (VideoToolbox): Cinestar A / reordered B / no-mkd C / +ara D → identical PIDs
  per language, D adds only 3020; duplicate stereo eng → 1916; deu→2149, scr→3180 (relabel to mva did
  not move it), xzq→3916 overflow; v1 and legacy env byte-identical to 1.2.0 (200/300/301/400–403);
  off = legacy; EPG and bin_data refused (explicit map warns), escapes copy to 590; CC eng 7122 /
  spa 7399; 4-slot mosaic 1000–1003 / 3000, 3002 with default and changed codes. Spec + results:
  `analysis/ptvencoder-spec-T009-output-stream-plan-v2.md`.

## 🏁 1.2.0 (2026-09-13) — RELEASED. Content-identical to `1.2.0-pre10` (banner bump only).

**What 1.2.0 adds over 1.1.0** (pre1 → pre10, 2026-08-08 → 09-10, each entry below):
- **CC (EIA-608) → DVB-teletext** (`-cc_extract`, pre1–pre3): single-input and multiview, one extraction
  per slot, teletext page model with the mandatory away-switch, G0 subset signalled correctly (every
  non-English language rendered the wrong alphabet before), captions placed where the source put them.
- **`-cc_style faithful|block`** (pre5–pre7): default FAITHFUL (the page mirrors the CC snapshot for
  snapshot); `block` opt-in for downstream renderers that choke on snapshot churn (Metropolitan → WebVTT),
  with the 5 s clear after the last screen change and the ≥1.5 s pacing floor (`PTV_CC_BLOCK_HOLD_MS`).
- **The source's EIT no longer poisons our output** (pre4): the lavf-synthesized bin_data PID that made
  ffprobe wait 118 s and sync_check false-restart healthy channels is refused.
- **Deterministic output PID plan** (pre8, `-pid_plan`, DEFAULT ON): video 200, audio 300+, subtitle 400+,
  data 500+, keyed on CONTENT (source language, disposition, codec) so a provider re-ordering its mux
  cannot move a language to a different PID. `-pid_plan off` = legacy.
- **Interleaver: a queued SCTE-35 packet no longer disarms the 200 ms flush** (pre9, patch 0002): the
  cause of chunked delivery, fixed-time "egress dead" exits and the dead-rung RSS leak on every channel
  with a DATA stream plus sparse subtitles (NOCTOCODE glo-2 was the loud case).
- **A tolerated udp ENOMEM no longer leaves the muxer's aviobuf dead** (pre10): one real fifo-full blip
  after a source stall used to become a guaranteed 60 s "egress dead" exit (cor-3 MV_2x2_RAV daily at
  02:17 CDT for 16 days; the three live-transcoder mosaics during the 2026-09-10 relay outage).

**Release gate PASSED — canary soak 2026-09-09 → 09-13 (pre9 from 09-09 19:20 BST, pre10 from 09-11 00:58
CDT; live-transcoder 9 + cor-3 32 processes), glo-1/2/3 on pre9 from 09-10 06:21 BST, pre10 adopted by
natural restarts (52 of 100 channels by 09-13 08:53 BST):**
- **Zero fatal markers attributable to pre9/pre10** in seven read-only sweeps (egress-dead, memory
  runaway, write-failed, MUXGUARD span, MUXTOL escalation) across all six boxes; the scan covers every
  run from its first pre9 banner, including runs that died and respawned and runs spanning log rotation.
- **The pre10 class was seen surviving live three days running:** MV_2x2_RAV rode through its 02:16 CDT
  catch-up overflow on 09-11, 09-12 and 09-13 with one to two `[PTV-MUXTOL]` lines and no exit — the
  first survivals since 2026-08-26.
- **The pre9 class is gone on the wire:** every DATA+subtitle channel checked (NOCTOCODE, GBN, GB_News,
  RAV) delivers with ≤154 ms maximum inter-datagram gap and zero silent half-seconds (was 2.8 s gaps).
- **GB_News 32-minute output watch (owner ask, 09-11):** 0 continuity errors, 0 PCR steps (40 ms
  interval exact), 0 DTS reordering faults, 0 wire gaps >200 ms on all five rungs; PCR delivery jitter
  ±50 ms (p5–p95). `test-results/gbnews-output-watch-20260911.md`.
- **RSS** medians 408–530 MB on every box; the only growth is the known slow multiview residual
  (~200 MB/day on the RAV-slot mosaics, restart-bounded; tracker A17).

**Known limitations shipped (contained, each tracked in `analysis/ptvencoder-progress.md`):**
#53 async-pad bound (A4: a video-dead feed with audio flowing pads to the 8 GB MEMCAP in minutes —
Avivando, Riff_TV, Stingray; provider tickets + fix queued first in 1.2.x) · input TIMEOUT ends the run
instead of re-opening (A1) · `video_size 0x0` when the probe finds no SPS/PPS (A2) · mid-run PMT /
stream-set change not handled and not logged (A19) · data-copy whitelist and language→PID pin map (A5,
A6, slipped from 1.2.0) · multiview RSS step residual (A17). Release patch set:
`patches/v2/release-1.2.0/` (0001–0006, chain-verified on clean upstream `master fc4b523596`).

## 1.2.0-pre10 (2026-09-10) — a tolerated ENOMEM no longer leaves the muxer's aviobuf dead

**Patch `0001` only** (`ptvencoder.c`, mux thread, `[PTV-MUXTOL]` path — 2 lines + comment).

- **Symptom:** cor-3 `MV_2x2_RAV_Newsmax_OAN_Salem` exited with `[PTV-MUX] rung 0 egress dead 60s` at
  02:17 CDT on 15 of the last 16 days (25 exits total in the retained logs, since 2026-08-26), still on
  pre9; `MV_2x2_Curiosity_Channels` once (2026-09-09 22:01). Log shape every time: one `[PTV-MUXTOL] …
  ENOMEM (1 tolerated)` then a tolerated count climbing by ~2230 per 10 s = **every single write
  failing at the normal mux rate** until the 60 s exit — the drain never "freed a slot".
- **Measured cause:** the ENOMEM arrives through the muxer's `AVIOContext`. `aviobuf.c writeout()`
  is sticky: once `s->error` is set it never calls the protocol write again, and `mux.c
  write_packet()` returns `pb->error` for every later packet. So the FIRST genuine fifo-full blip
  (a catch-up burst after a source stall) turned into a guaranteed death 60 s later; "pkt dropped,
  channel survives" was only ever true when there was no aviobuf in between. Reproduced locally on
  the pre9 build (output `fifo_size=8000` = 1.5 MB, `SIGSTOP` 10 s at t=30 → catch-up burst): one
  real ENOMEM at the resume, then 5651 failures in 60 s, `muxed` frozen, wire dark once the fifo had
  drained; the exit would have fired 2 s after the fixture ended.
- **Fix:** after counting a tolerated ENOMEM/EAGAIN, clear `m->ofmt->pb->error` when it equals that
  errno, so the next write reaches `udp_write` again. The chunk that overflowed is lost either way
  (that IS the tolerated blip; TS continuity counters jump once). Everything else in the MUXTOL
  path — the 60 s dead-egress escalation, `PTV_NO_MUXTOL`, the fatal path for other errnos — is
  unchanged.
- **Evidence:** same test on the fixed build: exactly ONE `[PTV-MUXTOL]` line, wire back immediately
  after the 10 s pause (224–362 pkts per 0.5 s, continuous), `muxed` 8025 vs 2450 frozen before.
- **What triggers it in production (cor-3):** the RAV source stops for ~15 s at 02:15 CDT every day
  (`video_q refilled after 15793ms empty`, BANK escalated to its 12 s ceiling); the multiview slot
  holds, then catches up faster than the `bitrate=` egress ceiling → the fifo fills once → ENOMEM.
  Surviving that blip is the intent; the source event itself is the provider's.
- **Sweep lesson recorded in the tracker:** a soak scan must start at the FIRST pre-N banner of the
  window — starting at the latest banner hides any death that was followed by a respawn.

## 1.2.0-pre9 (2026-09-09) — interleaver: a queued SCTE-35 packet no longer disarms the 200 ms flush

**Patch `0002` (`libavformat/mux.c`, one hunk) + this banner bump.** No ptvencoder.c behaviour change.

- **Symptom (NOCTOCODE-GB_News-AI_SUBS, glo-2, since the channel was added on 2026-09-04):**
  `[PTV-MUX] rung N egress dead 60s` exits at the SAME three wall-clock slots every day
  (11:2x / 14:2x / 19:1x BST), `[PTV-MEMCAP]` 8 GB kills every 5–6 h with 4 of 6 rungs silent on
  the wire, and permanently chunked delivery (1–3 s wire gaps + catch-up bursts at the `bitrate=`
  ceiling). Log signature of the leak state: exactly ONE `[PTV-MUXTOL] … ENOMEM (1 tolerated)` per
  dead rung, then silence while RSS grows at the rung's mux bitrate.
- **Measured cause:** `mux.c ff_interleave_packet_per_dts()`. Patch 0002 excludes
  `AVMEDIA_TYPE_DATA` from `nb_interleaved_streams` and from `noninterleaved_count`, but a QUEUED
  DATA packet still counted in `stream_count`. The `max_interleave_delta` (ptvencoder: 200 ms)
  flush is guarded by `nb_interleaved_streams == stream_count + noninterleaved_count`, which is
  then off by one — so whenever an SCTE-35 packet sits in the queue the bound is OFF and the only
  remaining flush rule is "every interleaved stream has a packet queued". This source sends an
  SCTE-35 heartbeat every second, NVENC holds video ~1 s (subs/DATA bypass the delivery gate and
  lead at the interleaver), and the output carries four sparse interleaved streams (three DVB-sub
  tracks with 3–4.5 s gaps + an intermittent teletext PID): the interleaver flushed only when the
  sparse tracks coincided (3–4 s chunks); when they paused at programme junctions the hold lasted
  the pause (~75 s, RSS +110 MB) and the release burst overran the 5.4 MB udp fifos (fixed
  `fifo_size=28672` per rung while the burst scales with rung bitrate → high rungs die, 2000/3000
  survive) → ENOMEM → the 60 s death. Once ALL streams including DATA were queued at once
  (`stream_count` 8 vs 7 interleaved) nothing could ever be popped again → unbounded queue → the
  RSS leak. Onset captured live 14:24:38–14:27:28 BST: wire dark on all six rungs for 75 s while
  `muxed` kept climbing, `udp-tx` idle, kernel send queues empty — a hold inside libavformat.
- **Fix:** exclude DATA (and SMPTE-2038, which upstream already treats the same way in the other
  two counters) from `stream_count` too. DATA packets are still queued and popped in DTS order
  exactly as before; SCTE-35 timing on the wire is unchanged.
- **Evidence (Rule 0, `ptv-v2` build, 100 s capture of the real source, `libx264 -rc-lookahead 25`
  as the NVENC-latency stand-in — VideoToolbox realtime has no ~1 s hold and hides the effect):**
  DATA mapped: 17/191 silent 0.5 s bins, max gap 2.79 s; DATA unmapped: 0/191, 190 ms; a 45 s
  pause of the three sparse subs reproduced the whole production signature (92/161 silent bins,
  23.6 s gap, one ENOMEM, dead rung, RSS +47 MB); the same fixture on this fix: 0/191 silent bins,
  188 ms max gap, no ENOMEM. Instrumented diag run named both phases (`stream_count=6 nonilv=2`
  during the pause, `stream_count=8 have=11111111` after the burst).
  Report: `test-results/noctocode-interleaver-20260909.md`.
- **Exposure:** any channel whose output has a DATA stream AND a sparse interleaved (DVB-sub /
  teletext) stream, since 0002 (2026-06-19). MV_2x2_RAV (cor-3) has no DATA stream — its 02:17
  egress-dead exits are a different, still-open mechanism.
- **Still open, tracked:** the aviobuf write error is sticky (`writeout()` never retries after
  `s->error`), so a rung that ever hits ENOMEM keeps failing every write until the 60 s exit —
  "pkt dropped, channel survives" is only true for the fifo-full blip if the bound above holds.

## 1.2.0-pre8 (2026-09-02) — `-pid_plan`: the output PID layout is a function of the CONTENT

**Patch `0001` only** (`ptvencoder.c` / `_legend.c`). libav* untouched: mpegtsenc already honours
`AVStream.id >= 16` as the PID (`mpegtsenc.c:1190-1224`, the same path `ffmpeg -streamid` uses).
`-pid_plan off` restores the pre7 behaviour exactly — same PIDs, same PMT, same stream order.

- **Symptom (owner, Cinestar):** the four DVB-subtitle languages landed on DIFFERENT output PIDs
  between restarts. The CDN is about to key on our PIDs, so this had to stop being possible.
- **Measured cause:** the SOURCE alternates between two mux variants carrying the same four
  languages — PIDs `0x475-0x478` ordered hrv,slv,mkd,srp, and PIDs `0x12d-0x130` ordered
  slv,hrv,mkd,srp. `resolve_plan` expands `-map 0:s?` in INPUT INDEX order and nothing ever set
  `st->id`, so mpegtsenc numbered the output `start_pid + i` = **the source's order**.
- **Fix — a class-based decimal plan, ON BY DEFAULT.** Each class owns a 100-PID window:
  **video 200, audio 300+, subtitle 400+, data (incl. SCTE-35) 500+**. Applied per output; every
  ABR rung is its own SPTS and gets the identical plan (multiview too). `st->id` is set on every
  output stream before `avformat_write_header`, and the streams are REORDERED into plan order so
  the **PMT ES loop reads in PID order**. PCR needs no configuration — mpegtsenc puts it on the
  first video stream, which is now PID 200. The PMT stays on the muxer default 4096, outside
  every window (a base that did collide is already a hard error inside mpegtsenc).
- **The order within a class is a TOTAL order**, so two runs over the same content always agree:
  1. tracks this run mapped or synthesised, in their own order — the rung's video; transcoded
     audio in `-map` order; CC→teletext tracks in `-cc_slots` slot order;
  2. then COPIED tracks, by: SCTE-35 first (data class) → **source language** (absent last) →
     a **content sub-key** (subtitles: plain before hearing-impaired, from
     `AV_DISPOSITION_HEARING_IMPAIRED`, which lavf derives from the DVB `subtitling_type`,
     `mpegts.c:2223-2231`; audio: **more channels first**) → codec name → **input index** →
     source PID → source stream index.
  The language key is the **SOURCE** `language` tag, deliberately not what `-metadata:s:<t>:N`
  puts on the wire — an operator relabel must never renumber PIDs. The input index precedes
  every source-side key, so renumbering one multiview slot's source cannot move another slot's
  PIDs. Source PID / source stream index are the **residual tie only**.
- **What it guarantees, and what it does not.** A provider that RE-ORDERS or RENUMBERS its mux
  cannot move a language to a different output PID. It does **not** cover: (a) two copied tracks
  identical in every key above — they are indistinguishable by content and keep the source's
  relative order, so swapping *their* source PIDs swaps their output PIDs; (b) a track that
  DISAPPEARS — PIDs are packed densely, so losing `mkd` shifts `slv`/`srp` down one PID each. A
  language→PID pin is the tracked follow-up; until then a CDN-keyed channel needs a source whose
  track SET is stable.
- **Option:** `-pid_plan video=200,audio=300,subtitle=400,data=500` overrides any subset of the
  bases; `-pid_plan off` is the legacy layout. **`PTV_PID_PLAN` wins over the flag** (same
  precedence as `PTV_CC_STYLE`). Bases must be 32..8000 and the windows must not overlap, else
  `EINVAL` with the reason, before anything is opened. A class overflowing its 100 PIDs is a hard
  error at plan time — it never silently wraps into the next class.
- **Startup `[PTV-PID]` lines** print the plan source and, per stream,
  `pid=<n> <class>/<codec>/<language> <- in#K:S` (or `mosaic` / `cc in#K`), for ops and the CDN.
- **Unchanged, deliberately:** the per-type OPTION indices. `-c:a:N`, `-metadata:s:s:N`,
  `-disposition:a:N` still count in `-map`/resolve order (CC tracks own `s:0..s:(n_cc-1)`, copied
  subs follow), because they are applied at stream creation, before the plan runs. Verified:
  `-metadata:s:a:1 language=…` / `-disposition:a:1` still land on the copied AC-3, now PID 301.
- **CHANGED, and downstream-visible:** the PHYSICAL output stream order. The plan reorders the
  muxer's stream array, so CC→teletext now LEADS the subtitle class instead of trailing the
  copied subs. Anything selecting a track by output stream POSITION (`0:s:0`) rather than by PID
  or language sees a different track. Select by PID or language.
- **Gate:** Cinestar source variant A (hrv-first, PIDs 0x475+) and variant B (slv-first, PIDs
  0x100+) through the same command produce a **byte-equal PMT** — 200 video / 300 aac eng /
  301 ac3 / 400 hrv / 401 mkd / 402 slv / 403 srp, PCR PID 200. `-pid_plan off` is PMT-identical
  to a pre7 binary on Cinestar, NTD (`-cc_extract`) and AWE (SCTE-35); the NTD teletext wire and
  `[PTV-CC] done` counters are identical in all three modes and the oracle passes (hamming 0,
  bad framing 0, 115 page events).

### review round (adversarial review, FIX-FIRST) — 7 findings, all addressed

The stream REORDER itself passed review: every emission site takes `pkt->stream_index` from
`ost->index` live, and every per-stream table is either built after `write_header` or indexed by
INPUT stream. What did not pass was the sort key and the promise made for it.

- **F1 (ship-blocker) — multiview cross-slot bleed.** `pid_ent_cmp` compared `src_pid` before
  `in_idx`, so same-language tracks interleaved by SOURCE PID across inputs: renumbering only
  slot 1's source moved slot 0's four subtitle PIDs (402→403, 406→407, 408→409). **Fix:** input
  index is compared BEFORE any source-side key. Re-gate — slot 0 fixed, slot 1 fully reordered
  *and* renumbered (0x100→0x300 block): the two runs' PMTs are **byte-equal**, slot 0 keeps
  402/404/406/408 and slot 1's languages keep 403/405/407/409.
- **F2 — same (language, codec) pair flipped on a renumber.** `twohrv_C` vs `twohrv_D` (two `hrv`
  subtitles with their source PIDs swapped) flipped 400↔401. **Fix:** a CONTENT sub-key before
  the source keys — subtitles: plain before hearing-impaired (`AV_DISPOSITION_HEARING_IMPAIRED`,
  which lavf derives from the DVB `subtitling_type`, `mpegts.c:2223-2231`); audio: more channels
  first. Re-gate: with one of the two `hrv` streams marked hearing-impaired (`subtitling_type`
  0x10→0x20, injected with TSDuck), C and D produce a **byte-equal PMT** and the same source
  stream owns 400 in both. Isolated audio proof — two AC-3/eng tracks differing ONLY in channel
  count: the 6-channel track takes 300 in both source orders. **Residual, documented:** two
  copied tracks identical in every content key still fall to source order, so the plain C/D pair
  still flips (and only that pair — slv/srp stay on 402/403 in all four runs).
- **F3 — dense packing is not stable against a MISSING track** (lose `mkd` and slv/srp shift down
  one). Not fixed this round; the legend and this entry now say so instead of promising more than
  the sort delivers. A language→PID pin is the tracked follow-up.
- **F4 — `snprintf` into `buf[256]` silently truncated a long spec** (`data=5001` → `500`, a
  valid-looking DIFFERENT plan). Now `EINVAL` with the length and the limit.
- **F5 — the PHYSICAL output stream order changed vs pre7** (CC teletext leads the subtitle class
  instead of trailing the copied subs). Called out above and in the legend.
- **F6 — `[PTV-PID]` printed the WIRE language while the sort used the SOURCE tag.** The column
  now prints the source tag and, when an override differs, both: `eng(wire:mva)`.
- **F7 — a duplicate class key silently last-won.** Now `EINVAL`.
- **Review-round gate numbers:** single-input A vs B PMT byte-equal (unchanged); MV A/B PMT
  byte-equal (F1); `twohrv_CH` vs `twohrv_DH` PMT byte-equal (F2); AC-3 6ch→300 in both orders;
  SCTE-35 keeps 500 against an alphabetically-earlier `bin_data` on the other slot; `-pid_plan
  off` PMT-identical to pre7 on Cinestar/NTD/AWE with zero `[PTV-PID]` lines; NTD oracle
  unchanged (115 headers, C4 20, hamming 0, framing 0, libzvbi events 115) and `[PTV-CC] done`
  identical; 9-case parse matrix all correct; zero warnings; `leaks -atExit` 0 leaks.

## 1.2.0-pre7 (2026-08-29) — block mode: a PACING FLOOR under the advances

**Patch `0001` only** (`ptvencoder.c` / `.h` / `_legend.c`). `faithful` is byte-identical to
pre6 on the wire, and so is `block` with the floor disabled.

- **Symptom (owner, watching block mode live on NTD):** *"it looks too fast to read for me."*
  Measured on the live pre6 wire (3 min): **54% of block advances arrived less than a second
  after the previous one**, p10 line-visible **1.4 s**, minimum **1.0 s**.
- **Mechanism:** NTD's captioner flushes whole sentences in BURSTS — several completed lines
  inside ~1 s, then 3-6 s of quiet. pre6 advanced the displayed window the instant a line
  completed, so a burst became a rapid-fire repaint. The lines were right; their *rate* was the
  source's, not the reader's.
- **Fix — pace the ADVANCES, never the text.** A completed line (scroll-detected, stall-flushed
  or derived from a screen replacement) joins a per-tap FIFO instead of moving the window. The
  display advances ONE step at a time, no sooner than **`PTV_CC_BLOCK_HOLD_MS` (default 1500 ms,
  env override, 0 = off)** since the last displayed advance. During a burst the queue absorbs the
  lines and the window trails the source by a bounded amount; the quiet periods drain it.
  - **Nothing is ever dropped.** Latency is bounded by advancing FASTER, not by discarding
    dialogue: at **3** queued lines the floor drops to `max(800 ms, HOLD/2)`, at **6** to 400 ms
    (both clamped to the configured hold, never raised). An instantaneous 4-line burst onto a
    non-empty screen shows its last line at 0.8+0.8+1.5+1.5 = **4.6 s**; the queue can only grow
    while the sustained line rate beats the floor, and NTD's is one line per 1.7-5 s.
  - **Three things are never delayed:** a line onto an EMPTY screen (the floor protects what is
    already up, and there is nothing to protect); an IN-PLACE update of the bottom line (the
    stall-flushed line a speaker resumed, a pop-on correction — no text moves under the viewer's
    eye), which also does not restart the floor; and a completed POP-ON FLIP, which is the
    source's own deliberate presentation and goes up the moment it reaches the front of the queue
    (a roll-up backlog queued ahead of it still drains first, at catch-up pace).
  - **A source EDM DRAINS, then erases:** the paragraph's closing lines keep advancing and the
    erase waits behind them in the deferred-erase slot (the erase timer stands down while the
    queue is non-empty), so a paragraph's last lines still reach the screen. The 5 s clear is
    gated the same way — queued lines are pending screen activity.
  - A source erase now stops tracking the typed row IMMEDIATELY even while the display drain is
    still running; without that split the 2.5 s stall rule published the closing line a SECOND
    time behind the erase (caught by the new unit case P2).
- **Measured, pre6 -> pre7 on the captured NTD source (120 s, same fixture the owner's channel
  produced):** advances <1 s **51% -> 14%** and every remaining one is the documented catch-up
  band (0.80-0.97 s) or an in-place growth — **zero paced advances below the 800 ms catch-up
  floor**; p10 line-visible **1.00 s -> 2.30 s**, p25 1.43 -> 3.00; **68/68 distinct lines present,
  in order** (nothing dropped), worst display lag **4.0 s**. AWE 300 s: 151/151 lines in order,
  page lives <1.2 s **23% -> 6%**, all **10** legitimate blanks preserved at identical positions,
  zero text->blank->same-text blinks. TruBLU + Daystar_esp (pop-on, never latch): teletext wire
  **byte-identical** to pre6. `-cc_style faithful` and `PTV_CC_BLOCK_HOLD_MS=0` block: teletext
  wire **byte-identical** to pre6. Oracle PASS on all six runs (hamming 0, bad framing 0).
  Unit rig: 57 pre6 assertions byte-identical with the floor off, plus 25 new pacing assertions
  (burst pacing, catch-up at depth 3, EDM drain-then-erase, clear waits for the queue,
  empty-screen immediacy, queued in-place growth, `HOLD_MS=0` = pre6, queue release on reset)
  — **82/82 PASS**, clean under AddressSanitizer.

  **REVIEW ROUND (adversarial review, verdict FIX-FIRST — all findings applied before ship).**
  The reviewer found that **a source EDM arriving INSIDE the floor destroyed the block**, and
  built the repro that proves it (`adv6` E1/E2, `adv2` B1/B2). The chain: the EDM queued the
  paragraph's closing line and nulled `blk_cur`; the source's next one-row snapshot then had
  nothing to match, fell into the screen-replacement branch with no finished rows, and cleared
  the DISPLAYED block while queued lines were still pending; the pump's empty-screen rule then
  fired (0.167 s advance — below every documented rung) and put the closing line on screen
  ALONE; and because `blk_erase_pending` outlived the erase that new text had superseded, the
  drain-completion `cc_block_reset()` went on to wipe the block, `blk_sent` and the freshly
  tracked row — leaving the page with neither text nor an erase until the encoder's 10 s
  backstop. Three fixes, all needed: **(a)** new text supersedes the erase AND the drain waiting
  for it (`blk_erase_pending = 0` in `cc_tap_rect`); **(b)** the "nothing finished in this
  replacement" clear is queued as a `replace` step instead of firing under a drain; **(c)** the
  drain-completion reset clears the DISPLAY only, and only when nothing new is tracked. A step
  that emits nothing (a clear step, or a push whose block is unchanged) no longer restarts the
  floor, since it moved no text. Also from the review: the queue-full bound is now documented
  (~16 s of backlog at saturation, unreachable on measured channels), the dead second cap check
  in `cc_block_queue` is gone, `blk_y` parity is restored in the no-finished-rows case, and the
  **"nothing is ever dropped"** claim is corrected everywhere — a **timeline rebase** flushes the
  queue with the rest of the assembly (correct: those lines are stamped on a dead timeline), and
  the queue advances on VIDEO FRAMES, so a frameless input freezes both the queue and a pending
  erase (accepted; the 10 s stale timer is the backstop).

  **Re-gated after the fixes.** AWE 300 s: the three wire sites the reviewer found
  (77.244 / 136.103 / 148.281 s) now show the closing line **paired with the line above it, 2
  rows, exactly as pre6** — 'of the same name.', 'through the eerie mist.', 'for that perfect
  picture.'; **all 10 clears present**, each preceded by identical text (two land 0.87 s / 0.43 s
  later, purely because pacing shifted the advances ahead of them); advance-composition histogram
  **identical to pre6**; 150/150 lines in order once the still-being-typed final partial the
  300 s cut lands inside is trimmed from both (the only whole-run difference, and it is not a
  completed line). NTD 120 s unchanged by the fixes: advances <1 s **51% → 14%**, and every one
  of the 10 is a catch-up-band advance (0.80-0.97 s) except a single 0.40 s in-place growth;
  p10 line-visible **1.00 → 2.30 s**; 68/68 lines in order; GATE-2 row-count parity clean; worst
  lag 4.0 s. `faithful`, `PTV_CC_BLOCK_HOLD_MS=0` (NTD **and** AWE), TruBLU and Daystar_esp:
  **sliced-VBI byte-identical** to pre6. check.sh PASS ×7, hamming 0, bad framing 0. Rig
  **92/92 PASS** with the two regressions pinned as P8/P9. `leaks -atExit`: **0 leaks** on both
  the rig and a 45 s block+pacing encoder run (the earlier "no report" was the shell wrapper;
  ASan cannot answer this — LeakSanitizer does not exist on Darwin). The measurement harness was
  itself at fault and is fixed: the old set-based completeness gate reported 151/151 OK on the
  very pair that carried the regression, and now also compares **per-line page composition** and
  the **advance-composition histogram** — re-run against the pre-fix wire it reproduces all three
  sites exactly.

## 1.2.0-pre6 (2026-08-29) — block mode: the stall-flushed block no longer blinks off

**Patch `0001` only, one line + comments** (`ptvencoder.c`). Found by the owner on NTD within
hours of block mode's first live run (`PTV_CC_STYLE=block` via supervisor env — the env override
path worked as designed).

- **Symptom (owner-measured, exact):** the same two-line block goes out, blanks after **exactly
  2.502 s**, and comes straight back 0.17–1.14 s later — a viewer-visible text→blank→same-text
  blink, 3–4 per 150 s. Metropolitan's behaviour (erase ends the cue; text after a clear is new
  text, not deduplicated) is correct and unchanged.
- **Mechanism:** the STALL branch (`cc_block_timers`) publishes a line that stopped growing at
  2.5 s — but did not refresh `blk_act_us`. The 5 s CLEAR therefore kept counting from the last
  SOURCE character and fired `CLEAR−STALL = 2.5 s` after the stall-published block went up. A
  speaker resuming a natural ~6 s pause then repainted the identical window. Every one of the 4
  live blanks and 6/6 fixture blanks sat at +2.502 s — `CLEAR−STALL` plus one frame.
- **Fix:** a stall publication counts as screen activity (`blk_act_us = cur_us` in the stall
  branch). The clear rule is now uniformly "5 s after the last screen CHANGE": typing-driven
  emissions already refreshed it; the stall flush was the one screen change that did not.
- Verified on the captured NTD source that produced the live blinks: **6/6 blinks → 0 blanks**,
  oracle PASS (89/89 page events, hamming 0, away-switch intact). Legitimate clears preserved
  (AWE 300 s block run: 10 blanks — source EDMs + real caption silences — all still there).
  Unit rig updated: T4 now asserts the clear at 5 s after the last screen change (its old
  expectation WAS the blink), new T4b regression pins text→blank→same-text = never; 58/58 PASS.
  `faithful` untouched (the change is inside the block-only timer path).

## 1.2.0-pre5 (2026-08-26) — `-cc_style`: the teletext page mirrors the CC (default), block mode opt-in

**Patch `0001` only** (`ptvencoder.c` / `.h` / `_clock.c` / `_legend.c`); the teletext encoder is
unchanged.

- **`-cc_style faithful|block`, default `faithful`** (env `PTV_CC_STYLE` overrides; one value for
  the whole run, like `-cc_lang`, with every multiview slot assembling independently).

  **Owner-directed (2026-08-26): the teletext subtitles stay the SAME as the CC** — the captions
  are American and their viewers are the source's viewers, so the default transmits every cc_dec
  snapshot verbatim: words type out and lines scroll exactly as on the source channel. `>>` /
  `>>>` speaker and topic markers, music-note rows, indentation and the source's own line breaks
  all reach the wire exactly as the channel wrote them under EITHER style; `-cc_style` only picks
  WHEN a roll-up line is transmitted, never what it says.

  `block` (opt-in, per channel) exists for downstream renderers that turn the per-snapshot page
  churn into visual artefacts (e.g. a teletext→WebVTT conversion): cc_dec hands us a snapshot of
  the whole 608 screen on every caption-memory change, and a roll-up window grows word by word,
  so transmitting every snapshot puts a HALF-WRITTEN line on the wire every ~300 ms. `block`
  transmits only lines the source has FINISHED.
  - a line is finished when the window SCROLLS, or when it has not grown for 2.5 s (a speech pause;
    the line stays open, so a resuming speaker extends it in place instead of starting a new one);
  - the growing bottom row is NEVER transmitted;
  - **the block holds the SOURCE's own window depth minus the row being typed** — `hold =
    clip(depth - 1, 1, 3)`, so RU3 (the common US news window) shows 2 completed lines, RU4 shows
    3 and RU2 shows 1 — and it SCROLLS UP as the source's window does: the oldest line drops off
    the top, the newly finished one enters at the bottom. The depth is measured, not assumed: it
    is the DEEPEST carriage-return snapshot the input has produced, and two returns are required
    before that measurement displaces the RU3 default. A window that has just restarted shows two
    rows whatever its RU setting is, so the instantaneous count is not the depth: reading it as
    one cost AWE its opening line (`>> Welcome to Travel in Style,` vanished from the wire at
    54.888 s until this was fixed). Measured on AWE (RU3 by its own 608 control codes): 23
    carriage returns show 3 rows, 4 show 2, and all 4 of those are the first return of a burst;
  - no caption activity for 5 s clears the block, through the existing deferred-erase path, so the
    last block still gets its 1.2 s minimum display. An explicit source EDM still clears at once —
    and the line being typed when it arrives is published FIRST, so a paragraph's closing line is
    not lost;
  - the block rides the newest line's own position, so the encoder still stacks one contiguous
    band: a two-line bottom-band block lands on teletext rows 22+23 (three lines: 21+22+23), a
    source-positioned one stays put.
- **POP-ON SOURCES ARE UNTOUCHED.** Block assembly engages only after a roll-up CARRIAGE RETURN has
  been positively observed — the bottom row seen to GROW, and that exact text then reappearing on
  the row above. A pop-on source cannot produce the first half (it flips whole screens from
  non-displayed memory) and paint-on cannot produce the second. Measured: TruBLU and Daystar_esp
  are BYTE-IDENTICAL to pre4 under `-cc_style block` (teletext wire md5 over the whole capture),
  and `-cc_style faithful` on a roll-up source is identical to pre4 as well (the one snapshot that
  differs across 274 is the truncated final partial line, and the pre4 binary differs from ITSELF
  there between two runs).
  A pop-on caption **flipped in over live roll-up content** — an ad break on a US news channel —
  is a different thing, and it DOES reach block assembly. It is finished text by definition, so it
  goes out whole and at once; see the completeness rule below.
- Measured on AWE (roll-up, 300 s, local capture, pre4 → pre5 `block`): transmissions
  **274 → 158** (82.2 → 47.4 per 90 s), rows on the wire **751 → 297**, snapshots showing an
  unfinished line **122 → 1** (the one is pre-latch), roll-up window `{21,22,23}`×215 → blocks
  `{22,23}`×130 + `{23}`×16. `>>` rows on the wire **17 → 8** — fewer only because block mode
  transmits far fewer snapshots of the same dialogue; every `>>` line still carries its marker.
  `check.sh` PASSes on every output: hamming 0, framing 0, away-switch intact (page 8FF headers ==
  page 888 headers), and raw-libzvbi page events == transmissions under both timestamp models
  (block 169==169, faithful 289==289).
- **CC rebase survival: the wire is RECONCILED TO THE ENCODER.** After a `> PTV_CC_REBASE_US`
  backward house step every packet we emit sits at or below the stamp the muxer still holds, so
  `[PTV-MUXGUARD]` refuses it — while the ENCODER, which is upstream of the drop, processes it and
  advances its display state anyway. The two diverge for the whole window, and the divergence
  outlives it. So the emitter remembers that stamp, notes that packets were dropped, and at the
  first ACCEPTED stamp re-asserts whatever the encoder's own state says the viewer should be
  seeing: the page if one is up, an ERASE if it is blank. **This is unconditional** — it no longer
  rides the keepalive, which is why the review measured the pre-fix re-transmission firing in only
  10 of 16 forced-rebase trials; all 16 now reconcile (11 by substitution, 5 because the crossing
  event was a CAPTION, or an ERASE against a page the encoder still had up, and settled the screen
  itself).
  The `!page_up` half is what could freeze a viewer's page for good: a source EDM
  accepted-but-dropped inside the window leaves the receiver on the pre-rebase caption AND disarms
  the encoder's 10 s stale backstop, which only fires while it believes content is up. It takes two
  events, forced by the encoder: it will not write an erase page for a page it thinks is already
  down (`if (ctx->content_active) return write_erase_page(); return 0`), so the page is re-asserted
  first — invisible to a viewer who is looking at exactly that page — and the erase rides the next
  keepalive (≤ 1 s), with the re-armed 10 s stale timer underneath. Measured on TruBLU with the
  rebase forced at 60 s: pre-fix the receiver held a caption the encoder had already erased from
  93.864 s to 98.465 s (4.6 s); post-fix the owed page goes out at 95.562 s and the page is BLANK
  at 96.563 s.
  ⚠ **`ccmux=` on a rebase is NOT fixed, and deliberately so.** The obvious companion change — have
  the mux threads clear `mg_last` for the teletext stream — was built and live-fired on 2026-08-26
  and **kills the channel**: `mg_last` is only ptvencoder's MIRROR of the authority, which is lavf's
  own `sti->cur_dts`. Clearing the mirror does not move lavf's high-water, it only removes
  `[PTV-MUXGUARD]`'s protection, so the backward packet reaches the muxer and EINVALs it. Measured
  on a forced 29.3 s rebase: with the reset, `non monotonically increasing dts to muxer in stream 2`
  → `[PTV-MUX] rung 0 write failed ... exiting for supervised respawn`; without it, `ccmux=40` and
  the channel carries on. Driving ccmux to zero across a rebase needs the STAMPS held above lavf's
  high-water — a clock-design change, not a silenced guard.
- `PTV_CCTEST_REBASE_AT_S=<t>` (TEST ONLY, 0 = off and byte-inert) forces one baseline rebase. It
  exists because the live trigger is an h0 move and a source PTS jump cannot stand in for it:
  `[PTV-LAYERA]` absorbs those upstream (measured, −8.0 s jump → `applied_offset=7.829s`, `reset=0`).

### Adversarial review round (2026-08-26)

The review confirmed clean, by measurement: the default `faithful` flip is **byte-inert** (AWE
300 s teletext wire md5 identical to pre4 across repeat runs), pop-on identity holds (TruBLU and
Daystar_esp byte-identical under `block`), zero leaks, and the block state is per-tap and
thread-clean. Six findings were fixed in the same working tree:

1. **Block mode swallowed pop-on flips inside a latched roll-up channel.** The screen-replacement
   branch held the bottom row back unconditionally, so a one-line ad-break caption reached the
   viewer 2.5 s late and a two-line one arrived half now, half 2.6 s later. It is now COMPLETE
   CONTENT when a roll-up row was being tracked AND the new bottom row is not a continuation of
   it. The obvious rule — "≥ 2 rows means pop-on" — was tried and **rejected on measurement**: it
   takes AWE's unfinished-line count from 1 to 4, because (a) after any `cc_block_reset()` the
   source's 608 screen still holds rows and its next snapshot can be 2 rows with a mid-word bottom
   (`an` → `and also, a ry`), and (b) cc_dec **re-renders** characters — a typewriter apostrophe
   delivered as U+2019 and re-sent as U+2018, three times in 300 s — which breaks the prefix test
   in the growth branch and drops a still-growing row into this one (`in the late ’` →
   `in the late ‘70s`). The new `cc_str_continues()` (UTF-8 aware, last character of the prefix
   allowed to differ) catches that class. Result: AWE `block` unfinished-line rows stay at **1**
   (pre-latch), transmissions stay at **158**, and the wire is byte-identical to the pre-review
   build — no local fixture carries a mid-latch flip, so the behaviour change is proven by the
   unit rig (`blocktest` T12/T14/T15), not by a stream.
2. **A dropped ERASE could freeze the viewer's page.** See the rebase-survival entry above.
3. **The synthesised 5 s block clear inflated `eheld=`.** It entered the deferred-erase hold as if
   the source had asked for a blank screen; `eheld=` is defined as source erases held by the
   minimum-display rule. It no longer counts (AWE `block` 300 s: `eheld=17 → 16`). Deferral,
   re-arming and the wire are unchanged.
4. **`[PTV-CC] presentation style:` never printed on some multiviews.** It was gated on the input
   index, so a run whose `-cc_slots` excluded input 0 logged nothing. Gated on the extraction index.
5. **Dead code removed:** `consumed` in `cc_block_feed()` (never reassigned) and
   `CcTap.last_emit_src_us` (no readers or writers anywhere in the tree).
6. **Stale comments corrected:** the push loop's "a source that narrowed its window" (it cannot —
   the depth measurement is a running max), "the source's own EDM still clears immediately" (it is
   deferred against minimum display like any other), the "POP-ON SOURCES ARE UNTOUCHED" /
   "byte for byte" claims (qualified per 1), the help text's vestigial style-translation sentence
   and the `- ` rows line, and `PTV_CC_STYLE` is now documented as OVERRIDING the CLI flag. The
   `blk_y == -1` sentinel is now guarded identically at all three writers.

## 1.2.0-pre4 (2026-08-12) — the source's EIT stops poisoning our output

**pre4 = pre3 + this one exclusion. Only patch `0001` needs a refresh; `0006` is unchanged.**

- **A source carrying DVB EIT (PID 0x12) made every prober of our output hang.** lavf synthesizes
  an `epg` data stream for that PID, `-map 0:d?` copied it, and the muxer re-emitted it as a private
  bin_data PID: an EIT with the wrong service context that no receiver reads as EIT, on a PID that
  never yields codec parameters — so an `ffprobe` with default options burns its whole probesize
  (~118 s) before reporting anything. That is what turned the fleet's sync_check into a restart loop
  on healthy channels: RAV 7×, Weather_nation 15× in 6 days (measured cor-1 2026-08-12, where the
  copied PID had also gone near-silent, 231 packets in 27 h against a 3.3 pkt/s source EIT).
- **EPG/EIT is now never copied** — wildcard-mapped (`-map 0:d?`, logged INFO) or named explicitly
  (`-map 0:d:1`, logged WARNING; the output is broken junk either way). SCTE-35 and every other data
  codec ride the copy path exactly as before: on an EIT source the PMT keeps its SCTE PID unchanged
  and only the EIT PID disappears, and on a source with real splice sections the sections still reach
  the wire. Non-EIT channels are untouched (identical stream lists and PMTs).
- ⚠ On an EIT channel the output carries one stream fewer, so anything counting *physical* output
  stream indexes past the data streams shifts down by one. Audio/subtitle specifiers are unaffected
  — data streams never numbered them, so `-metadata:s:s:N` / `-disposition:a:N` still land where
  they did — and input-side maps (`SV_SCTE35=<idx>` → `-map 0:d:<idx>`) resolve against the input,
  which is unchanged. Precise about the one exception: OUTPUT-side *data* numbering
  (`-metadata:s:d:N` / `-disposition:d:N`) compacts when the EPG stream disappears — unobservable
  on the TS wire (mpegtsenc writes no metadata/disposition for DATA streams) and unused anywhere in
  the fleet, but if a d:N output specifier is ever introduced, it counts the compacted list.
- `PTV_ALLOW_EPG_COPY=1` restores the old copy behaviour (runtime escape hatch — this refusal is
  the one that overrides an explicit operator `-map`, so it gets one). After an EPG refusal the
  `passthrough N stream(s)` line still prints (with 0) so its absence never looks like a fault.

## 1.2.0-pre3 (2026-08-12) — languages render correctly; captions sit where the source put them

**Needs BOTH patches (`0001` + `0006`) — the language fix lives in the encoder.** Until this is
deployed, every non-English channel broadcasts the WRONG ALPHABET.

- **⭐ The G0 national subset was signalled one bit low (C11-C13 instead of C12-C14)** — the row
  bytes were always correct, only the label was wrong, so Spanish/Portuguese decoded as **Swedish**
  on a real receiver (Daystar on air: `Señor→Seöor`, `qué→quÖ`, `¿→é`), German as English, French
  as Swedish, Italian as French. After: **zero wrong glyphs** for eng/spa/por/fra/deu/swe/ita +
  cze/slk, verified by real-libzvbi unicode render on the wire.
  ⚠ The encoder's own mislabelled comment caused it, and `ttxwire.py` had COPIED that comment, so
  the auditor was blind to it — the suite now decodes from ETS 300 706 directly and `check.sh`
  cross-checks the signalled table against the 0x56 descriptor language.
  ⚠ Receiver-region caveat: code 3 = Czech/Slovak in ETS region 0 but **Turkish in libzvbi's
  default region 16** (codes 0/1/2/4/5/6 agree in both). An intermediate fix deleted Czech from a
  region-16 measurement mislabelled region 0 — restored, caveat documented.
- **English/Italian G0 tables corrected** (10/13 and 6/13 positions were ASCII where the wire
  renders `← ½ → ↑ — ¼ ‖ ¾ ÷`: `[MUSIC]` rendered `←MUSIC→` on every English channel) and the 13
  national wire bytes now come only from the table lookup, with documented fallbacks
  (`[`→`(`, `♪`→`*`, `£`→GBP on non-£ subsets).
- **Caption row position honoured**: news feeds place captions top-of-screen to avoid their own
  lower-third (Law&Crime: 7 of 22 top-positioned) — those now sit on top teletext rows. 608 rows
  ≥11 pin to the bottom band exactly as before (roll-up base rows alternate within 12–14; a
  narrower band made one feed's block jump rows 38×/90 s with a C4 flash each — caught in review,
  wire byte-identical now on every bottom-anchored source). Non-contiguous top+bottom screens
  split correctly.
- **Corrupt frames feed cc_dec before being dropped** (a lost EOC/EDM pair wedged a page);
  **REANCHOR2-band backsteps (≤3 s) keep captions instead of deleting them at the muxer**, with an
  erase floor so a caption→clear pair can't hit the wire 1 ms apart; **`ccmux=`** extends counter
  truth to the wire (teletext-only, per rung per packet, same name on single/MV stats + done lines).
- Multi-rect A53 payloads no longer let an erase discard same-frame text (`mrect=`); `{\` in
  caption text no longer kills the caption; literal `<b>/<i>/<u>` tags one source embeds in its own
  608 stream are stripped (`x < y` survives); per-channel INFO logs the language→subset→nibble
  choice and unmapped languages WARN (⚠ **RAV_Espanol's audio is tagged `eng`** — it needs
  `-cc_lang spa` in its channel config).
- Viewer-visible beyond the fixes: `[MUSIC]`→`(MUSIC)`, `♪`→`*`, `£`→`GBP` on non-£ subsets,
  English gains real `½ ÷ —` glyphs.

**Verified:** per-language round trips (0 wrong glyphs ×8 languages); all 7 live-source encodes
pass `check.sh` (events == transmissions, PES 139/323 only, one 0x56, 0 hamming/framing); NTD /
TruBLU / Weather_nation / Newsmax2 wires byte-identical where unchanged; 7-min sustained run flat.
**Not verified:** the erase floor engages only on >1.2 s re-anchor excursions, which cannot be
provoked locally (measured cap ~965 ms) — fleet soak watches `ccmux=` and caption→C4 wire gaps.

## 1.2.0-pre2 (2026-08-10) — teletext page model: the away-switch, and captions that stay up

pre1 put captions on the wire; pre2 makes them appear on a real decoder and stay readable. **This
one needs BOTH patches** — `0001` and `0006` — because the page model lives in the encoder.

- **The away-switch is MANDATORY, and pre1 shipped without it.** A C4-less page transmission raises
  **no `VBI_EVENT_TTX_PAGE` at all** in plain libzvbi. Measured with a purpose-built oracle
  (Homebrew libzvbi 0.2.44, *without* ffmpeg's `last_p5` workaround — i.e. what VLC uses): page
  events == C4-carrying transmissions − 1. So pre1's "C4 on every caption page" was load-bearing,
  and the flash it caused could not be removed on its own. Real broadcast teletext is safe at ~5%
  C4 (GB News page 888: C4 on 9 of 171 transmissions) **because a blank filler page runs
  continuously between subtitle transmissions**, making every subtitle header a fresh page
  instance. pre2 copies the mechanism: blank filler page appended to every content PES (7 data
  units, `1 + 46*7 = 323` bytes, `(323+45) % 184 == 0`), C4 only at a genuine block start.
  Page-888 events, pre1 → pre2: trublu_in0 43→**61** (61 captions), trublu_in1 39→**72** (72),
  NTD **1→79** (79), Weather_nation **1→122** (122), Newsmax2 20→**167** (167), Law_Crime 6→**13**.
  Flash (C4 arriving with content already on screen) 44.3% → **3.3%**.
  ⚠ **Never validate a page-header change with ffmpeg's own teletext decoder**:
  `libzvbi-teletextdec.c:618-628` sets C4 in `p[5]` then stores the MUTATED byte, so once any
  header carries C4 every later same-page header is treated as C4-set forever — it structurally
  cannot show this regression.
- **Up to four content rows, bottom-anchored 20..23** (three-row → 21/22/23, verified by decoding
  MRAG off the wire). Two rows truncated **43 of 43** three-row captions on a US roll-up feed and
  4 of 56 on TruBLU; source and wire now match exactly (distinct missing lines 1 → 0). One- and
  two-row output is byte-identical to pre1.
- **A deferred erase is re-armed when a newer caption goes up.** It previously kept the *previous*
  page's clear deadline, so a caption could be wiped ~1 frame after appearing: measured lives of
  **1 ms** (2 per 120 s feed, natural) and up to 0.53 s under accelerated cadence — worse than the
  0.3–0.6 s the minimum-display rule exists to prevent. Wire result: shortest caption life
  0.00 s → **0.43 s**, captions under 1.2 s 11 → 9, dts bumps 2 → 0, and zero violations of "a
  caption terminated by an erase in under 1.2 s" across four fixtures.
- **`cclate` is now wire truth** — counted in `cc_emit` after the encode like every other counter,
  so a queue-full drop or an erase answered with a keepalive no longer reports as a delivered
  clear. `ccheld` counts a clear once on entry, so `cclate <= ccheld` holds structurally.
- **A non-BCD `-cc_page` is rejected** (`0xFF`, `0x9A`, `0x00`): these were accepted and produced a
  stream whose PMT reads "full page 965" and in which *both* decoders find zero captions.

**Two measurement corrections carried into the code comments.** (1) The minimum-display rule is
driven by **POP-ON**, not roll-up: three real roll-up feeds (NTD, Weather_nation, Newsmax2 source
multicast) are RU2/RU3 + CR with **zero EDM**, so a roll-up source never asks for a clear.
(2) The "max page life 6.6 s vs the source's 3.5 s" that motivated the deferral was a
**`tsp -P teletext` artifact** — it attributes a cue start to a preceding stuffing-only keepalive.
Read off the wire, max page life is 3.24 s and unchanged by the rule. Use CCExtractor or decode the
page addresses directly.

**Verified:** all six v2 patches apply in order on clean upstream `master`, and every touched file
in the patched tree is byte-identical to the source that was measured; raw-libzvbi event counts on
six sources (above); four F1 fixtures; multiview 4 PIDs with correct pages/languages, dead slot
`QUIET` at 60 s, `-cc_slots "0,3"` → 2 tracks; 10 s stale-content clear at +10.010 s; `-cc_page
0x99 -cc_magazine 3` → PMT full page 399 + filler 3FF; one 0x56 descriptor, C6=0/C7=1/C8=1
preserved, 0 hamming/framing errors, 0 MUXGUARD drops, 0 house-stamp backsteps.

**Confirmed on air (owner observation, 2026-08-10, TruBLU output):** four rows of subtitles
rendered, and captions visibly stay up longer. That closes the four-row gate below — row 20 never
occurred in any local window, so it had been exercised by construction only.

**NOT verified — soak gates:** the `shown_since_us` backstep reset is by inspection only (the demux
absorbs the step before the tap sees it, in both bands); and **VLC itself was not run** — the oracle
is the same libzvbi version, which is a strong proxy, not the article. Given the away-switch
near-miss, confirm on a real STB before fleet-wide, and prefer a ROLL-UP channel (NTD,
Weather_nation) for the soak: those are where the missing away-switch cost 78 of 79 captions.

## 1.2.0-pre1 (2026-08-08) — CC (EIA-608) → DVB-teletext

**New capability, so a new minor line.** Ported from legacy patch 0005 **minus coalescing** (the
CDN owns that) and extended to multiview.

- **`-cc_extract`** (+ `-cc_slots` / `-cc_lang` / `-cc_page` / `-cc_magazine`; `PTV_NO_CC=1` kill
  switch). OFF by default — output is byte-identical to a build without the feature when the
  option is absent.
- **One INDEPENDENT extraction per participating input.** Single-input is just N=1; on multiview
  each slot gets its own `cc_dec` (on that input's own decode thread), its own `dvb_teletext`
  encoder, its own subtitle track per rung, and its own page (BCD-walked from the base: 888, 889,
  890, 891). Each slot's captions are stamped on **that slot's own `h0`** — the same anchor its
  audio rides — which is what keeps them on their own dialogue instead of the mosaic's leader.
  The legacy implementation guessed here and always bound input 0.
- **Per-slot naming:** CC tracks own the LOGICAL subtitle indices `s:0..s:(n_cc-1)` in INPUT
  order (copies numbered after), so `-metadata:s:s:N language=mva` applies the multiview
  convention. The tag on the wire is the metadata; the G0 national subset still follows the REAL
  source language, so a slot tagged `mvc` still renders its Spanish.
- **Observability:** `cc=caps/erase/keep/a53` on the single-input stats line, per-slot
  `in<k>:.../cc=<caps>/<a53>` on the multiview one, `[PTV-CC]` first-caption / QUIET / RESUMED /
  reset lines all carrying their slot.

**⚠ A binary reporting 1.1.0 may or may not have this** — three builds carried that banner
(released 1.1.0 without CC; an intermediate that got the teletext ENCODER via patch 0006 but not
the option, because patch 0001 was not regenerated; and the intended one). Check the option, not
the banner: `ptvencoder -h 2>&1 | grep cc_extract`.

**Verified:** 9/9 deterministic encoder fixtures; four live SRT feeds x 200s (err=0 drop=0); 2- and
4-slot mosaics with distinct per-slot captions proven by an independent libzvbi decode; a killed
slot erases its page and keeps its PID alive; mixed dvb+cc numbering; byte-inert when off.

## 🏁 1.1.0 (2026-08-08) — RELEASED. Content-identical to `v1.1.0-rc1` (banner bump only).

**Release gate PASSED — 4-day fleet soak, 2026-08-05 → 08-08, ~243 channels on 8 hosts** (the rc
content ran on the canary tier from 07-30, so effectively 9 days on the code):
- **Zero FATAL, zero SIGSEGV, zero `[PTV-STALL]`** fleet-wide for the whole window.
- **Accumulator classes exercised and clean:** the 26.5h 33-bit PTS wrap was crossed by ~200
  channels within the same morning (48/56 readable on cor-1 alone past 27h) with **zero muxer
  EINVAL / MUXGUARD** — the class that froze Cinestar in July. 43 channels passed 3 days uptime
  with `lipsync=` flat and RSS bounded.
- **Lip-sync at gate time: 236/243 in band (≤50ms), nothing above 1s** fleet-wide.
- **Engines converging:** 140 RESYNC engages → 56 completes, 167 corrector parks, **0 circuit
  breaker ERROR-latches** in the final 2-day window.
- **Every desync intervention traced to a broken INPUT, never to healthy content:** 67 PIN-driven
  restarts over 16 channels in 5 days (160 flags → 122 confirmed → 67 restarts; 93 flags cleared by
  recheck, 4 channels flagged but never restarted). 37 of the 67 were one channel (K-TV) whose
  source mux was discarding 4.7% of video packets; after the provider was given the TSDuck evidence
  its rate went 37 → 3 → 0/day. **Zero PIN restarts on a healthy feed in the entire soak.**
- **First unattended save of a previously-unownable class:** a multiview 2×2 slot pinned at +2.7s
  with its corrector storm-disarmed and no mv-RESYNC to take over → detected, confirmed, restarted,
  +13ms (2026-08-05). That class cost 30 hours of on-air desync in July (NewsNation) because nothing
  could see it.

Known limitations carry forward UNCHANGED from the rc entry below (F7 bank-blind bake / >5s
gate-silence / T5 confirm-on-flipped-reading / no mv-RESYNC / ZENLIFE dying-feed runaway) — each with
containment, each with a named 1.1.x fix vehicle; see
`analysis/ptvencoder-f7-silence-fix-plan.md` and #58 v0.5 §9–§10. Release patch set:
`patches/v2/release-1.1.0/` (0001–0005, chain-verified on clean upstream `master fc4b523596`).
**v1.0.0 remains the rollback anchor.**

## 1.1.0-rc1 (2026-08-05) — CONTENT FREEZE, tag `v1.1.0-rc1` = pre30.1 `c43094bbf9`

Release candidate for v1.1.0 (the fleet-wide milestone, roadmap #43). The tag sits on the EXACT
commit the whole fleet runs (build `N-125856-g2ae2413488`, banner still reads `1.0.1-pre30.1`) —
tagging the running content instead of a banner-bump build preserves the banked soak uptime
(canary tier since 2026-07-30; fleet-wide incl. cor-1/cor-2 since 2026-08-05, ~100% adoption
after the restart waves). At release: one banner-bump commit → tag `v1.1.0` → one build.
**Content freeze on `audio-batch`: docs-only commits until v1.1.0.**

**Soak gate (7 days, through ~2026-08-12), pass criteria stated up front:** zero
FATAL/segv/[PTV-STALL] fleet-wide; RSS bounded — MEMCAP kills confined to the known leak channels
at a stable ~1-2/day; no silent >5s desync that outlives PIN_DESYNC detection; engines converging
(completes/parks accruing, circuit breaker never ERROR-latching). These are the v1.0.0 gates plus
the sensor-backed criteria that build could not express.

**What 1.1.0 adds over 1.0.0 (the pre9→pre30.1 line, headline items):** the passive residual
lip-sync SENSOR (`lipsync=`, owner-certified against the wire oracle) → the residual-sync
CORRECTOR (default-ON, band ≤350ms) → RESYNC hard-reset engine for the >350ms band (default-ON,
audio-late whole-step jump cut + audio-early video IDR-skip walks with hs self-attribution) →
recovery re-anchor + wall-evidence split (#63 storm fix) → glue classifier (#33) → broken-AAC
tolerance + rebuild escapes (#38/#42/#46) → AFMT rebuild re-anchor → MEMCAP/MUXTOL/MUXGUARD
guardrails → PPS-dedup (patch 0005, the 40GB storm-heap fix) → mv sensor port + mv corrector.
Wedge classes fixed: #32 (pre8), EINVAL zombie (pre26), egress-pressure death loop (pre27).

**Known limitations (all documented, all with containment — none is a 1.0.0 regression):**
1. **F7 bank-blind whole-step bake** — an armed bank disables the wall-evidence split; on
   chronically bursty feeds (63 channels at the 12s ceiling) an asymmetric event can erase a real
   hole and bake the difference (Avivando −5.9s, 2026-08-03). Contained: sync_check PIN_DESYNC
   auto-restarts. Fix = #58 §9/A4 per-event disturbance test (1.1.x).
2. **>5s gate-silence** — above the corrector's implausibility bound, RESYNC's confirm gates can
   decline with zero log output. Contained: PIN_DESYNC. Fix = decline-reason logging (1.1.1).
3. **T5 confirm-on-flipped-reading** — a RESYNC confirm timer can fire on a reading whose truth
   flipped during the window; measured live at ±30s (AlrightTV 2026-08-04); the engine walks its
   own overcorrection back (self-correcting double excursion). Fix needs the FX-I redesign (1.1.x).
4. **No mv RESYNC** — multiview slots have corrector+PLL only; a slot pinned >5s has no in-process
   owner. Contained: PIN_DESYNC (proven live: mv 2×2 slot +2.7s → restart → +13ms, 2026-08-05).
   Fix = mv-RESYNC with #24 (1.1.x).
5. **Dying-feed async runaway (ZENLIFE class)** — video trickle drives unbounded aresample pad;
   bounded by MEMCAP (~10min respawn cycles). Fix = #53 + async-pad rate bound (1.1.x).

External containment shipped alongside (transcoder repo): sync_check.sh PIN_DESYNC — content-domain
pinned-desync detection from the `lipsync=` sensor with engine-activity awareness (`96647ea` +
multi-audio token fix `fb08f66`); day-1 in production: 16 flags → 9 confirmed → 5 channels
restarted, incl. the first unattended save of a class no in-process engine could own.

## 1.0.1 (pending) — mv-audio robustness batch

(8d) PRE30.1 — RESYNC vskip walk survives its own post-seam starvation dups
(2026-07-30, driven by the first live vskip fires).

LIVE EVIDENCE (i24/cor-3, three identical arcs 2026-07-30): every vskip seam was followed
~2s later by "walk ABORTED (new event)", turning a tens-of-seconds walk into a 5.5-minute
two-stage arc — 14:26 CDT: ENGAGE +2081ms → vskip 1560ms (1 whole GOP) → abort at R=+619ms
→ settle 300s → re-ENGAGE +543 → chunk → COMPLETE −1ms; 14:51 CDT: same shape through the
PARTIAL-GOP ESCAPE seam (vskip +1320ms, 0 GOPs). Control: glo-2/RNTV (same binary, calm
pipeline) completed two multi-seam vskip walks the same day with NO abort — the abort is
environment-coupled.

MEASURED ROOT CAUSE (reproduced locally: bursty 2s-burst delivery + a cushion the skip
mostly consumes; edge-naming instrumentation): the walk's own vskip consumes buffered
video; the next inter-burst delivery gap then starves frame_q and the output dups — one
house_skew tick per dup — while the audio thread idles the same gap. Its next evaluation
sees ONE >1.25-tick hs jump, ptv_recanchor's event-edge snapshot fires, and the walk
aborts its own seam's aftermath as an external disturbance ("new event" = the hs-step
edge — verified by naming the edge; NOT the g_shed_wall annotation, which feeds only the
corrector's event-ACTIVE hold and never the walk's abort check; the pll-acquire edge is
multiview-only and vskip walks are single-input-only).

FIX — hs-step SELF-ATTRIBUTION, directional + budgeted (not a blanket window):
- Arming: when the walk posts a vskip span to the executor (ENGAGE and every in-walk
  re-request), the span extends an hs "self-budget" (Σ posted spans + 2-tick slack),
  based at the house_skew value at first arming. Covers the PENDING phase too (a
  shallow-cushion executor starves frame_q while waiting for the stop IDR — dups begin
  before the seam is harvested) and both seam shapes (DONE and partial-GOP ESCAPE).
- Absorb rule (walk block, before the abort check): an event that is hs-ONLY, with a
  POSITIVE step (starvation dups only ever raise hs), while cumulative growth since
  arming ≤ the self-budget → absorbed with a WARNING line
  ("hs step +Nms absorbed mid-walk (own vskip's starvation dups; ...)"), walk continues.
- Foreign disturbances still abort: any other edge type (AFMT/rebuild/reopen/ledger/
  bank/epoch/glue — never gated), any negative hs step, or growth beyond the budget
  (a genuine input stall's dup run busts it within one gap; a ≥5s stall additionally
  trips the delivery-dead watermarks unchanged). Budget honesty: the posted span is
  refunded on REFUSED / executor-unresponsive recall, and shrunk by (requested −
  achieved) at DONE/ESCAPE, so the foreign-hiding room never exceeds what our skip
  could actually starve.
- Chunk-only walks (PTV_RESYNC_SILENCE / fallback) arm nothing — byte-identical abort
  behavior there. Corrector HOLD-on-recent-self-shed, dwell resets, and every
  RECANCHOR/corrector event path untouched.
- The walk's abort line now NAMES the edge ("walk ABORTED (new event: hs step)") —
  the live arcs' bare "new event" cost a full diagnosis round; grep-compatible prefix.
No new knobs (the budget is derived from the walk's own posted spans). Fixtures: FX-K
(multi-seam vskip walk under bursty delivery + shallow cushion survives its own
starvation dups to COMPLETE; the pre-fix binary aborts on the same harness), FX-K2
(foreign-disturbance control: a mid-walk sender stall must still abort the walk).
DEVIATION NOTE vs the task brief: the brief attributed the abort to the executor's
g_shed_wall/g_shed_cnt stamp and suggested tagging it; measurement showed the shed
stamp has NO path into the walk's abort check — the real carrier is the hs-step
snapshot edge, so the attribution tag lives on the hs axis (directional budget from
posted spans) instead. Verdict on the coordinator's "should walks yield in churning
environments?": yes for genuinely-foreign churn (everything outside the budget still
aborts), no for the walk's own seam aftermath (that self-abort is the live defect).

(8d-rr301) PRE30.1 ADVERSARIAL-REVIEW FIX (2026-07-30, on top of 8d):
- T1 OVERSHOOT CREDIT: the DONE/ESCAPE budget re-true only handled ach < req; the
  executor's stop rule and the rr30-T4 packet bound both land up to tol + 1 pkt
  (~290ms at the 250ms default) PAST the requested span — real self-caused starvation
  with only the 80ms 2-tick slack to cover it, so our own post-seam dups could bust
  the budget and re-open the false abort. The adjustment is now symmetric
  (budget += ach − req, clamped ≥0) — attribution stays bounded by what the skip
  actually consumed. Review verdicts: shed-no-path claim VERIFIED in code (abort
  inputs = 9 snapshot edges + delivery watermarks only; shed reaches only the
  corrector's event-ACTIVE hold + log annotation); budget clears on every walk exit
  (absorb check is inside the rsn_active block, fields reset at ENGAGE before re-arm);
  pre-fix pre30 binary FAILS FX-K 3/3 (aborts in the PENDING phase at R=+4502, zero
  seams) — non-vacuity proven against a 2d71edeede worktree build. FX-K live log:
  budget 4580 = 4500 posted + 2×40ms ticks, +360ms PENDING-phase absorb, COMPLETE.
  Harness: FX-K/K2's no-ENGAGE path now consumes a retry instead of failing the
  fixture (measured flake: a try with zero resync activity and healthy buffers).

(8c-rr30) PRE30 ADVERSARIAL-REVIEW FIXES (2026-07-29, on top of 8c):
- T1 WALK LIVENESS CEILING: item A's corroboration waits a moving sensor out "however
  long it takes" — with NO bound, a never-stable sensor (storm, jittery source) pinned
  rsn_active forever, and a pinned walk defers ALL other engines (corrector via
  resync_owns, RECANCHOR via its rsn_active gate) — a new wedge class. A walk with no
  seam progress for PTV_RESYNC_WALK_CEIL_S (600s ≈ 10x the worst measured post-seam
  settle; 0 disables) now aborts + settles, same posture as budget exhaustion. FX-J.
- T4 EXECUTOR RUNNING SPAN BOUND: the vskip stop rule evaluated only at KEYS, so a GOP
  longer than the fire-time estimate (film→ad, 1s→4s) dropped its whole REAL length —
  audio flipped LATE by the overshoot (a bigger desync than the one being fixed, plus
  hold+abort+settle before recovery). The drop loop now escapes mid-GOP past
  target+tol at PACKET granularity (overshoot ≤ tol + 1 pkt).
- T2b DONE-PATH DECODER FLUSH: a non-IDR stop key (recovery-point SEI also sets
  AV_PKT_FLAG_KEY) left pre-skip refs in the DPB; h264 frame_num-gap concealment then
  smears stale content under clean labels with NO corrupt flag — the claimed CORRUPT-
  check coverage does not exist on the SW h264 path. Clean-IDR resume now flushes
  (the selfheal deferred-reset recipe); the deadline ESCAPE stays unflushed (Session-109
  no-IDR posture) with its log/comment stating the real concealment behavior.
- T2a OFFSET-PUBLISH ORDERING: off_total store is release / content_index load is
  acquire — the relaxed pair let compiler/CPU reordering tear boundary vs total for
  in-flight pre-boundary frames.
- T3 STALE-REQUEST RECALL: after the walk gave up on an unresponsive executor (or an
  event abort), an un-picked-up g_vskip_req_us stayed posted — a decode thread
  unwedging minutes later would land a stale skip on a walk long gone (double actuation
  with the silence chunks that took over). Both paths atomically recall an unstarted
  request; a started one is left to land (real content edit; the sensor owns the truth).
- T9 SELF-PAD DELIVERY-DEAD GUARD: the walk's own 2s silence pad transits mux_q above
  the half-depth dead line while the wire drains it (~94 AAC frames vs PTV_QDEPTH/2=24)
  — pre29 never lived long enough to see it (the crossing check aborted first); item A
  unmasks it. Exactly the "mux_q backed up" reason is ignored inside the post-seam
  window; the 5s wire watermarks still abort a really dead wire.
Knob added: PTV_RESYNC_WALK_CEIL_S=600 (0 disables). Fixture added: FX-J (ceiling).
Full battery (A..J) re-run green on the fixed binary.
KNOWN + DEFERRED (documented, no code change): the confirm timer can fire on a reading
that decayed/flipped sign during the window (i24 08:58 −327ms on r0=+2081 — pre30 does
not change this); a same-side/flatness-at-expiry condition is recommended as a follow-up
but NOT hot-patched here because FX-I's designed fire train deliberately exploits the
flip (residue-pinned reopen fires LATE after a positive-r0 confirm) — the guard needs a
new test knob and an FX-I redesign together. The ESCAPE path's mid-GOP smear (see T2b)
is accepted, bounded by one GOP.

(8c) PRE30 — #69 RESYNC REFINEMENTS: post-seam sensor hold + video IDR-skip actuator +
sliding breaker (owner-approved 2026-07-29, driven by the first two production fires).

A. POST-SEAM SENSOR HOLD (the priority — live evidence 2026-07-29). The sensor reading
taken ~2-4ms after a seam is garbage: i24 applied chunk +2000 on R=+2081 (expected residual
+81) and the instant reading was −1035 — the mid-walk band-crossing check falsely ABORTED
the walk; the true value settled +125 flat only ~1-2min later (observed decay ~12ms/s).
Law&Crime's chunk +1708 on R=+1708 read −110 — in-band, so it COMPLETEd, luckily correct.
Root: the seam re-seeds the content-anchor EMA (rs_ma_seed=0) and readings during
re-convergence are biased. Fix, gating R-BASED WALK DECISIONS ONLY (event-edge aborts —
AFMT/rebuild/reopen/delivery-death — stay live on any reading):
  - After every seam (audio-early chunk, vskip, and the LATE whole-step fire) NO R is
    consumed for the COMPLETE / band-crossing / next-seam decisions for
    PTV_RESYNC_SEAM_HOLD_S (default 20s; 0 disables = pre29 walk decisions).
  - After the hold, acting on a reading additionally requires 2 consecutive samples ≥5s
    apart on the SAME side (in-band / crossed / still-over) moving <50ms between them.
    Justification for hold=20s despite the ~90-120s observed settle: a still-decaying
    sensor moves ~60ms per 5s at the observed 12ms/s — it NEVER reads stable — so the
    stability rule makes the walk wait out the transient however long it takes, while a
    settled sensor passes within ~10s of the hold expiring. The hold alone would have
    needed ~90s+ to make i24's reading trustworthy; hold+stability gets the right answer
    without hard-coding the decay time. (Deliberate strengthening beyond "2 same-side
    readings": same-side alone is defeated by a slow decay that parks on the wrong side
    for a minute — i24's would have double-aborted at any hold ≤60s.)
  - The inter-seam gap is now max(PTV_RESYNC_CHUNK_GAP_S, PTV_RESYNC_SEAM_HOLD_S) — a seam
    never fires on an unheld reading.
  - A reading inside the hold cannot OPEN a confirm timer (the LATE seam stamps the hold
    too) — an opened-on-garbage timer with |r0|>2s could otherwise confirm a
    wrong-direction second fire on the BIG window.
  - Confirm-window logic BEFORE an engage is untouched (no seam yet — the sensor is fine).
    Budget/abort/settle semantics unchanged.

B. VIDEO IDR-SKIP ACTUATOR for audio-EARLY walks (owner mandate: "drop video, not insert
silence"). The pre29 audio-early actuator mutes audio up to 2s per chunk. Default is now a
video jump cut: skip video content FORWARD at GOP granularity using the pre8 QSHED
machinery — the audio thread posts a target span, the DECODE THREAD executes it at the
video_q pop site (upstream of decode and the rung split, so every rung skips the same
content coherently), dropping whole GOPs from the head and decoding the stop IDR (the
QSHED shape: decoder input stays contiguous whole GOPs). Greedy whole-GOP rule: largest
whole-GOP total ≤ R + PTV_RESYNC_VSKIP_TOL_MS (250ms); the sub-GOP residual goes to the
corrector exactly like today's post-walk handoff. Label-neutrality: the achieved span is
published as a src-keyed offset subtracted in content_index() — output labels CONTINUE
monotonically while content jumps (the video mirror of the audio-late reanch_mono skip
seam; two-tier src-keyed so frames of earlier epochs still in frame_q keep their mapping) —
and the m_v EMA re-seeds at the first post-boundary emit (the rs_ma_seed=0 mirror). The
sensor sees the skip directly through m_v (out−src drops by the achieved span), so the walk
measures its own progress; ra_applied_us accounts it for the corroborated path exactly like
a door step. Audio is UNTOUCHED — no silence, no glue edit, no corrector event edge needed.
  - Default ON for audio-early fires; PTV_RESYNC_SILENCE=1 reverts to the pre29
    silence-chunk actuator (code path intact — it remains the fallback whenever vskip is
    not viable: multiview, no GOP estimate yet, GOP longer than R+tol, stale keys, executor
    REFUSED/ESCAPE/unresponsive).
  - Viability gate at fire/next-seam time: decode-thread-measured key-to-key span EMA
    (g_vgop_est_us) must fit R+tol AND a key must have passed within max(2×GOP,
    PTV_RESYNC_IDR_WAIT_S) — never start dropping into a stream that has stopped
    delivering IDRs.
  - If no usable IDR appears within PTV_RESYNC_IDR_WAIT_S (default 5s ≈ 2× typical GOP)
    the executor DEADLINE-ESCAPES: stops dropping, resumes decoding mid-GOP UNFLUSHED
    (the Session-109 posture; corrupt frames are dropped by the existing CORRUPT check
    until the next key), reports the partial span, and the walk falls back to silence
    chunks for the remainder (logged).
  - A/V ordering: the skip realizes as one jump cut; the walk is fire → item-A hold →
    assess residual → possibly another skip after max(gap, hold). Chunk budget/abort
    semantics carry over (achieved spans decrement the same budget).
  - Log lines: `[PTV-RESYNC] ... vskip <N>ms (<K> GOPs) applied (IDR jump-cut seam; ...)`
    (walk side) + `[PTV-VSKIP] skipped <N>ms ...` (executor side).
  - HONEST LIMITS (flagged for review): (1) the skip consumes BUFFERED content — on a
    shallow pipeline the IDR wait rides the frame_q cushion; if the cushion empties
    mid-wait the output dups and the dup-advanced label cursor eats part of the relabel
    (AVLOCK then realizes that part as audio delay = pad, the very thing being avoided) —
    bounded by the wait cap and self-correcting because the walk re-measures real R.
    (2) A sub-GOP residual >OK-band re-enters the walk as silence chunks (bounded < 1 GOP)
    — strictly better than pre29's full-R mute but not silence-free on every phase.
    (3) The whole-GOP overshoot beyond R+tol is possible when the head partial-GOP
    remainder alone exceeds the target (entry-gated by GOP-est ≤ R+tol, so bounded ~1 GOP;
    a resulting small negative R is owned by the crossed-band abort → corrector/LATE path).
    (4) SCTE-35/sub copied streams keep their source→h0 mapping (no orphaning, gates
    unaffected) but a cue's lead vs the SKIPPED video content shifts by the skipped span —
    same class as any content deletion upstream of the splice point.

C. SLIDING BREAKER WINDOW. The pre29 tumbling first-fire-anchored window reset its count
at expiry, so N fires straddling one boundary (e.g. 6 fires across it, 3+3) never armed
the breaker. Now a ring of the last PTV_RSN_RING(16) fire wall-times arms when
ts[newest] − ts[newest−(N−1)] ≤ PTV_RESYNC_BREAKER_WIN_S. PTV_RESYNC_BREAKER_N is clamped
into [2,16]. Escalating backoff / quiet-disarm (clears the ring) / no-dead-zone semantics
unchanged.

Knobs added (all pre30): PTV_RESYNC_SEAM_HOLD_S=20 (0 disables) · PTV_RESYNC_SILENCE=1
reverts item B · PTV_RESYNC_IDR_WAIT_S=5 · PTV_RESYNC_VSKIP_TOL_MS=250. Test-only:
PTV_RSCORR_TESTWALK_PAUSE_AT_S/_PAUSE_S and _PAUSE2_* (zero the walk inside a window —
the FX-I long-short-short fire train). Fixtures: battery re-based on pre29.1 (d3b10d2d37,
PTV_NO_RESYNC=1 kill-switch inertness gate); FX-C/F pinned to the silence path + short
seam-hold; new FX-G (item A), FX-H/H2/H3 (item B + control + escape), FX-I (item C, with
a measured straddle self-check). DEVIATION NOTES: the silence ENGAGE line now carries a
reason suffix (e.g. "(PTV_RESYNC_SILENCE)", or the measured key-age vs freshness limit) —
log-signature-identical tags, not byte-identical lines, vs pre29; FX-H tolerates a bounded
silence-chunk fallback for sub-GOP residuals (hard-gates zero-silence only on the
zero-chunk path) — see item B honest limits; FX-F1 runs 275s (the item-A hold + 2-sample
corroboration stretch the pre29 fire/walk cadence ~+20s against the 40s quiet-disarm
deadline). Fixture-round harness findings (test-scripts/repro/resync-fx.sh comments carry
the detail): ptvencoder's -t is a PER-OUTPUT-GROUP option — placed before -i it lands in
the input group and is silently ignored (the 2-rung runner hit it); a sparse-key source
joined mid-GOP fails the input probe (video_size 0x0), so explicit-src fixtures start the
receiver before the sender; force_key_frames expr needs the isnan(prev_forced_t) seed.

(8b) PRE29.1 — #69 RESYNC DEFAULT ON (owner 2026-07-29). pre29 shipped the engine opt-in
(PTV_RESYNC=1) as a deploy-safety stance, but that contradicts the project convention — new
engines arm by default on the pre train (RECANCHOR/MEMCAP/MUXTOL all shipped default-on with
a PTV_NO_* kill switch) — and the fleet deploy mechanics set no per-channel env, so an opt-in
flag would simply never arm. Flip: g_resync defaults to 1; the PTV_RESYNC enable knob is
REMOVED; **PTV_NO_RESYNC=1 is the kill switch** and restores byte-identical pre28 behavior
(the review-proven inert path). All other knobs/defaults unchanged. Fixture battery updated
(FX-A's flag-off state = PTV_NO_RESYNC=1; armed fixtures rely on the default). Safety stance
unchanged in substance: the 120s/60s confirm windows, health/stability gates, and the circuit
breaker are the protection — the flag was never the safety mechanism.

(8a) PRE29 — #69 RESYNC: THE LARGE-STABLE-R DEAD ZONE (owner verification 2026-07-28: the
lipsync= R checked 4/4 by eye against real channels — both signs, offsets up to 20s — the
sensor is CORRECT; a large STABLE R is a real on-air desync). Root cause of the dead zone:
above ~5s the corrector disarms R as implausible, and RECANCHOR's deletion-ledger
corroboration (rightly — the aseam pinned-R guard) refuses the uncorroborated class, so a
channel like RNTV (+14.4s) had NO engine allowed to act until restart. pre29 gives every
band an owner:
    |R| ≤ 50ms          nothing (the existing 20ms park / 80ms engage behavior, unchanged)
    50–350ms            corrector as today + ADAPTIVE SLEW: above 150ms |R| the 2ms/s clamp
                        rises to PTV_RSCORR_SLEW_FAST (default 5000 µs/s = 0.5% rate, below
                        the pitch JND — inaudible; 0 disables). Active regardless of
                        PTV_RESYNC; cuts a 300ms steer from ~2.5min to ~1min.
    >350ms (PTV_RESYNC=1) the RESYNC path — a SECOND ENGAGE PATH inside ptv_recanchor
                        (one engine, shared walk state = structural mutual exclusion with
                        the corroborated path). Corroboration is traded for TIME: a confirm
                        timer (PTV_RESYNC_CONFIRM_S=120; PTV_RESYNC_CONFIRM_BIG_S=60 when
                        |R0|>2s) during which R must stay over PTV_RESYNC_OK_MS=150, plus
                        every RECANCHOR engage-side health gate (delivery live, slip
                        parked, label health, no event within 10s), is the evidence. Two
                        seam types, both the proven [PTV-ANCHOR] door algebra + the exact
                        RECANCHOR self-edit recipe: audio LATE (R<0) = ONE whole backward
                        step, realized by the monotonic emission guard as a bounded audio
                        content skip (skip seam); audio EARLY (R>0) = chunked forward steps
                        (PTV_RESYNC_CHUNK_MS=2000 per PTV_RESYNC_CHUNK_GAP_S=5, budget
                        R+R/5) as aresample hard-comp silence (silence-pad seams). At fire
                        time any carried corrector trim folds INTO glue_off label-neutrally
                        (the ptv_rebuild_reanchor bookkeeping transfer) and the RECANCHOR
                        ledger AMNESTY runs (factored helper, existing path byte-identical);
                        the corrector's perm_disarm / lifetime authority accounting is NOT
                        touched. While the corrector defers to resync it keeps any ALREADY
                        ENGAGED steer running.
NO routine cooldown (owner decision: a seam costs <1s on air, a desync costs the whole wait
— throttling normal operation is wrong). After a COMPLETE the only gate before the next
reset is the trigger sequence itself — R over the band again + a fresh confirm window (the
natural seam-spacing floor, ~1 seam per 60-120s max). A CIRCUIT BREAKER exists solely to
surface+contain pathology (resync self-oscillation, extreme thrash-storm) at ERROR level:
PTV_RESYNC_BREAKER_N=4 fires within PTV_RESYNC_BREAKER_WIN_S=900 ARM it (one ERROR line);
armed, each further reset additionally waits an escalating backoff (fixed 120s ×2 → 600s
cap — the #49 ACQUIRE / pre27 AFMT-breaker escalating-interval pattern) and logs the
throttle at WARNING; PTV_RESYNC_QUIET_S=1800 below the band disarms it and clears the
history. NO-DEAD-ZONE invariant (owner): under no combination of flags, timers, or states
is an over-band R left with no engine allowed to act — while the armed breaker's backoff
(or an abort settle) blocks a re-fire, the corrector's deferral lifts and it engages even
above 350ms (fixture-asserted). BROKEN-SENSOR CEILING: |R| > 600s never fires (closes the
timer / aborts the walk) — the first fixture round live-fired the need: a sensor artifact
published R ≈ INT64_MIN with valid=1 and an unguarded fire stepped glue_off by −9.2e18µs;
the owner-verified real range is tens of seconds, beyond 600s is a broken sensor. Adaptive
fast slew carries ~rate×sensor-lag proportional overshoot (~50ms at 5ms/s, settles at the
base slew inside the park band); end-to-end park time for ~300ms offsets stays
settle-dominated — the fast rate's end-to-end win is at larger offsets and in the
no-dead-zone nibbling role. Stats: fired resets append rsn=N (absent-when-zero — the
healthy-channel line is byte-identical). Explicitly OUT of this pre: the video-side
IDR-skip actuator (QSHED-based, pre30 — resync only actuates the audio door); corrector
lifetime accounting unchanged; mv untouched (ptv_recanchor already runs only on the
single-input / non-follow path; the follow PLL owns content alignment). PTV_RESYNC
defaults OFF = pre28 behavior everywhere EXCEPT the adaptive slew, which is live by
default and changes pre28 behavior whenever an engaged corrector steers |R|>150ms
(PTV_RSCORR_SLEW_FAST=0 restores the exact pre28 clamp; every other code path is inert
with the flag off). Review fixes (r2): the corrector deferral lifts when resync's confirm
timer cannot run (label health out of band / unpublished — closes the timer every
evaluation, so deferring there recreated the dead zone; measured), and the 600s ceiling
also catches the exact INT64_MIN sentinel (llabs UB bypassed it). Test-only: the TESTWALK cap
now saturates by magnitude (negative bakes) and PTV_RSCORR_TESTWALK_DECAY_AT_S zeroes the
walk after t seconds (the transient/no-fire and breaker fixtures).

(7z) PRE28 — #67 THE STORM-STATE PPS-CHURN RUNAWAY (ENT-CORELINK-HTTV glo-2 2026-07-26:
    40.1GB RSS in 37min, run born into an active discontinuity storm; ~625 fully-dirty
    ~64MiB glibc heaps). Root cause is in libavcodec, so the fix ships as v2 patch
    0005-h264-pps-dedup (libavcodec/h264_ps.c): ff_h264_decode_picture_parameter_set
    allocated a fresh ~174KB refstruct for EVERY PPS NAL; the SPS path has an
    identical-content shortcut, PPS did not. Calm channels reuse the freed chunk (flat
    RSS); sustained storms interleave long-lived disc-buffer allocations into the same
    arenas so every churned PPS lands in fresh space and the arenas only grow. Fix =
    PPS mirror of the SPS shortcut (length+raw-RBSP memcmp vs pps_list[id] + SPS
    refstruct pointer-identity check -> keep existing object). Verified bit-exact vs
    stock ffmpeg 8.1.1 on identical-resend, one-bit-changed, and byte-identical-PPS-
    across-SPS-change fixtures; 174KB alloc rate under storm fixture -> 0. This
    fftools tree carries NO code change for pre28 (version bump only) — the content
    is entirely patch 0005. Known residual grower (bounded by PTV_RSS_CAP_MB, next
    release): aresample hard-comp gap-silence buffer churn from the non-converging
    storm-birth control loop (hsres climbing forever, vdlvhold pinned) — convergence
    fix tracked as the #63-adjacent control-loop item.

(7y) PRE27 (same release) — #62 THE EGRESS-PRESSURE MUX-DEATH CLASS (Praise_TV glo-2
2026-07-24: output udp uses bitrate= pacing + fifo_size=28672 ≈ 6.4s at the cap; every
supervised respawn's startup prime/catch-up burst filled the paced egress fifo ~6-7s after
anchor, udp.c returned ENOMEM from the write, and the pre26 always-fatal [PTV-MUX] path
killed the channel again — 7 deaths in a row, channel dark). The fatal path treated ALL
write errors alike; transient egress pressure is not label corruption.
1) [PTV-MUXTOL] errno filter at the mux write (mux_thread, per-rung thread-local state):
   ENOMEM/EAGAIN = tolerate — drop that pkt, count it, rate-limited WARNING (1/10s per
   rung) with rung/stream/errno/count, keep muxing. Everything else (EINVAL = the pre26
   backward-label crash class, EPIPE, EIO, ...) stays immediately fatal, unchanged.
2) Dead-egress ceiling: 60s after the FIRST tolerated failure of a failing run with no
   successful write in between escalates to the fatal path with a distinct message
   ("egress dead 60s") — a dark channel needs the respawn anyway; never a silent
   forever-throttled zombie. (Review hardening: first-failure-based, not last-success-
   based, so a >60s upstream stall + one transient catch-up error still gets 60s.)
3) [PTV-MUXGUARD] drop-span ceiling (pre26 review rider), STRICT (audio/video) streams
   only: a 60s guard-drop span on one A/V stream with no accepted pkt there likewise
   escalates to the fatal path (span resets on any accepted pkt on that stream);
   governed by PTV_NO_MUXGUARD as before. Sparse guarded streams (SCTE-35/teletext/
   DVB-sub) keep the pre26 drop-silently-survive posture — two isolated drops minutes
   apart (the sparse-PID wrap-aliasing class) must never kill the channel.
Kills: PTV_NO_MUXTOL=1 reverts 1+2 (any write error = fatal, pre26 behavior). Test-only:
PTV_MUXFAIL_SIM="<enomem|eagain|einval>:<start_s>:<dur_s>" makes the write path pretend
av_interleaved_write_frame failed during the window (unset = byte-identical);
PTV_MUXTEST_BACK_HOLD_S widens the pre26 one-shot backward-dts injection to a window
(sustains MUXGUARD drops to exercise ceiling 3); PTV_MUXTEST_BACK_TYPE=a|s|d targets
the injection at audio (default) or a sparse subtitle/data stream (verifies the
ceiling's strict-only scope).

(7x) PRE27 — THE MEMORY-RUNAWAY CLASS (ENT-CORELINK-HTTV glo-2 2026-07-26: 26.2GB RSS in
~46min on pre24, neighbors ENOMEM-killed by slice pressure; normal RSS 0.4GB). Hunt verdict
(memhunt, local pre24 fixtures + live Praise_TV thread/queue captures): the WEDGE does NOT
grow (measured flat 17min with input flowing, default AND deep-prime; every queue is capped —
video_q ≤2048 deep-prime, frame_q ≤PTV_FRAMEQ, mux_q 48, gate lists bounded, disc buffer
per-cycle-freed, udp fifo stock-bounded; Praise's vq=2048 was the CAP, not growth); storm
events step RSS once via AUTO-BANK/cushion escalation filling frame_q to cap (bounded
pool-peak ratchet, +600MB local). The UNBOUNDED axis is AFMT REBUILD COUNT: param-flapping
origins (CORELINK flaps 44.1<->48kHz across discontinuities — Riff_TV [PTV-AFMT] 2.9s before
its EINVAL death) confirm audio-path rebuilds forever; each rebuild churns the whole -af
graph (~2MB/cycle transient, live heap FLAT = allocator churn, which glibc's per-thread
arenas retain far worse than macOS); a 6s-flap fixture also reproduced pre24's full EINVAL
crash chain at rebuild #3 (60s) — and with pre26's crash fix the channel now SURVIVES the
storm, so the churn runs indefinitely. Two bounds, both new:
1) [PTV-AFMT] REBUILD-STORM CIRCUIT-BREAKER (audio_feed confirm block): an escalating
   minimum interval between rebuilds — 2nd rebuild within 120s starts at 2s, doubles to a
   60s cap, 120s of quiet resets; while held, changed-format frames keep dropping (the
   existing settling posture; flap-storm audio is upstream-garbage anyway) and a rate-limited
   WARNING names the hold. Bounds worst-case churn to ~1 rebuild/min. Covers ACHOP re-forms
   (same confirm site). Measured A/B (6s flap, 6-rung, ~6min): pre26 57 rebuilds vs memcap
   10 rebuilds + breaker lines. PTV_NO_AFMT_BREAKER=1 disables.
2) [PTV-MEMCAP] RSS CAP WATCHDOG (master watchdog thread, 10s samples): PTV_RSS_CAP_MB
   (default 8192, 0 disables) — WARNING at 75% (with a capture-now hint), FATAL + fflush +
   _exit(1) on two consecutive samples >= cap: one supervised respawn at a bounded size
   instead of a 26GB box-killer taking out neighbors. Linux /proc/self/statm; macOS mach
   task_info. Live-fired in gate (900MB test cap: warn + fatal + death <2s).
   Parse hardened (review finding 4): non-numeric PTV_RSS_CAP_MB = OFF with a warning
   (was: silently off), 0 < value < 1024 warns and clamps to 1024 MB (was: "8G" parsed
   as an 8MB cap = a ~20s respawn loop); one [PTV-MEMCAP] line states the effective cap.
   Ops note: MALLOC_ARENA_MAX=2 in the channel wrapper is a zero-code live A/B lever for
   the glibc-arena-retention half of the runaway.

(7w) PRE26 — THE BACKWARD-LABEL MUX-DEATH CLASS (NBS/CORELINK live 2026-07-25, 8+ crashes in
24h): wedge-free fatal exits + survive-first mux backstop + the emitter root-cause fix.
Kills: PTV_NO_MUXGUARD=1 disables the mux backstop (pre24 EINVAL-exit behavior). Diagnostics:
PTV_MUXDIAG=1 (gated, default off) enables an emission-point backward-label detector with a
composition-state dump. Test-only: PTV_MUXTEST_BACK_AT_S / PTV_MUXTEST_BACK_MS inject one
backward audio dts at the mux feed (gate fixture; unset = byte-identical).
SYMPTOM (live, canary+glo): relabel-flood provider channels (HTTV/Non-Profit/Riff/NBS class)
died with "[mpegts] non monotonically increasing dts in stream 1" → EINVAL → [PTV-MUX] exit,
which then WEDGED (exit() cleanup parked in futex_do_wait while udp-rx/CUDA threads ran) =
silent zombie until sync_check bounced it. Backward magnitudes −2794.7ms / −20778ms; libfdk
"Queue input is backward in time" in the same logs; splits/folds precede by 1-10min.
1) WEDGE FIX (measured: pre24 + a blocking-atexit shim stayed alive ≥30s after [PTV-MUX];
   fixed binary gone <2s, rc=1): the two non-main-thread fatal sites — [PTV-MUX] mux_thread
   and [PTV-NOVIDEO] clock thread, the only exit() calls in ptvencoder*.c — now _exit(1)
   after fflush(NULL): no atexit/cleanup handlers run from a worker thread.
2) [PTV-MUXGUARD] survive-first backstop in mux_thread, immediately before
   av_interleaved_write_frame: mirrors lavf's per-stream monotonic feed check exactly (strict
   for A/V, non-strict for sub/data, incl. the cur_dts!=0 quirk — fires iff the muxer would
   EINVAL) and DROPS the offending packet with a rate-limited WARNING + per-rung counter.
   Label-only (never re-stamps); the EINVAL fatal path remains as final backstop. Measured:
   the injected live-shape backward dts (−2795ms on the fanned-out audio) EINVAL-killed the
   guard-off binary at t=46s and was dropped guard-on with the wire at the +40ms harness
   baseline before and after (240s cell). It also caught the ROOT-CAUSE leak below (−2667ms)
   live in a fixture cell — channel survived where pre24 died.
3) ROOT CAUSE (fixture-reproduced on unmodified pre24 with the exact live signature — libfdk
   backward-input line + mpegts EINVAL at −2667ms, the live magnitude class): a BACKWARD door
   step left in the labels (flush-routed negative A-vs-V mismatch exp_hit / pad round-trip —
   the "aresample drops content" remedies) opens a window of |step| seconds during which the
   graph's emitted labels lead its door labels while swr realizes the drop (swr outpts is
   monotonic by construction — a LIVE graph can never emit backward; lavfi-verified, 0
   non-monotonic out of a −2.6s input step). An [PTV-AFMT]/ACHOP audio-path REBUILD landing
   inside that window destroys the swr state carrying the high-water mark: the new graph
   re-seeds output at the door labels, up to |step| behind the last emitted label, and the
   next emission is a backward DTS fanned to every rung. ptv_rebuild_reanchor (pre20) keeps
   the DOOR labels continuous but never protected the EMISSION side.
   FIX: arm the existing pre20 monotonic emission guard (reanch_mono) unconditionally at the
   rebuild-completion site in audio_feed (covers AFMT, ACHOP, and re-anchor-gated-off paths):
   post-rebuild frames drop until the first label exceeding the last emitted one — the
   interrupted drop's remainder realizes as the same content skip the old graph was mid-way
   through; releases with the existing [PTV-ANCHOR] guard line. Measured: the crash fixture
   on the fix = "monotonic guard released — 126 frames (~2646ms) dropped", 0 backward at mux;
   a 21-min flood with 15 alternating AFMT rebuilds = 10 real windows contained (2.2-2.6s
   each), 0 backward labels, 0 EINVALs — the same fixture killed pre24 at its second event.
   Invariants re-held on the fix binary: storm1 PRE/POST +40ms 0 erases; aseam +40ms pre+post
   (R-pinned relabel class untouched); agapseam ruler3 +320ms (the pre24 composite bound).
   NOTE: the owner-supplied canonical HTTV origin trace (double discontinuity + 16s dark +
   destroyed segments) does NOT crash pre24 by itself in fixture — its resume is near-
   symmetric (mism −31ms); the live chain additionally requires a backward-mismatch window ×
   a rebuild. Falsifiable prediction for the live logs: an [PTV-AFMT]/[PTV-ACHOP]/rebuild
   line sits between each crash's event cluster and its EINVAL.

(7w) PRE24 — #63 CORRUPT-STORM DESYNC: WALL-EVIDENCE SPLIT + CORROBORATED RECOVERY RE-ANCHOR.
Kills: PTV_NO_WALLEV=1 reverts Part 1's action at every touched site (provenance measurement
stays on); PTV_NO_RECANCHOR=1 disables Part 2. Tunables: PTV_RECANCHOR_SETTLE_S (300),
PTV_RECANCHOR_COOLDOWN_S (1800). v1.1.0 freeze gate; owner mandate 2026-07-24: "perfect a/v
lip sync once input is OK again, no matter what happened on input."
SYMPTOM (storm-diag 2026-07-24, arithmetic closed against a flash+beep ruler; live: OAN_Plus
+8.8s ear-confirmed, Avivando +4.9s on a +9.812s step, TV_Mundial +3.4s): a TEI corrupt storm
leaves a PERMANENT post-storm audio-early offset. storm1 repro: ruler +40ms → −4880ms baked;
ledger R=+4917 TRUE. Closed arithmetic: audio deleted (|ea|+|glue|) 17452ms − video deleted
(|ev|) 12534ms = +4918 ≡ ruler ≡ R.
ROOT CAUSE: REAL content holes (corrupt-discarded frames) were classified as label lies and
ERASED instead of padded, by three per-stream engines with no cross-stream conservation —
the A−V difference of erased totals IS the on-air offset:
  E1v LAYERA butt-joints every >1s VIDEO hole (video never had a gap discriminator);
  E1a audio erased whenever the gap verdict was unreachable (vcrossed — usually true
      mid-storm — or wall_gap < max(700ms, J/2); the J/2 boundary = Avivando's half-step bake);
  E2  pre23 conv rule B compared a NEW event's magnitude against a DIFFERENT event's
      bureaucratically-alive backlog (dl=2×mag+60s) → folded REAL storm gaps; 3 escapes →
      seam-park folded everything for 60min (−13418 of storm1's −17452);
  E3  (opposite sign) composite events (label step J containing a real gap W) got a
      WHOLE-step pad → audio LATE by J−W, sensor-blind (agapseam1: +5840ms, R wrong sign).
PART 1 — WALL-EVIDENCE SPLIT (g_wallev, [PTV-WALLEV]): split every forward label step J into
W = wall-absence-evidenced portion (clamp(delivery wall gap − cadence EMA, 0, J); floor
700ms; W:=0 under bank/bursty delivery — fall back to today, never guess) → PAD (labels keep
the hole; aresample pads audio, the house clock's starvation dups cover video) and J−W =
flowing/relabel portion → ERASE (as today). Sites: demux_unwrap gains a VIDEO gap/composite
discriminator (mirror of the v0.8.2 audio one; full-gap video does NOT stamp video_fwd_us,
so vcrossed becomes a truthful splice signal mid-storm) + the audio discriminator now splits
composites and holds full verdicts by per-stream evidence even when vcrossed; wallev-qualified
verdicts propagate to the disc buffer unconditionally (per-stream W conservation makes
one-sided handling safe); the LAYERA flush butt-joint preserves each crossing stream's W
(cumulative_ts_offset + W; rr24 F1: when the shared-flush tree overrides that offset the door
step becomes mism + W and THAT is what the flush registers — padded content = W exactly when
mism ≥ 0, and a negative mism collapses part of the hole out of the labels, posted as
unevidenced provenance so the recovery re-anchor corroborates and walks it back — the
whole-splice-with-audio-absence corner, mism ≈ −W, is recovered by Part 2 by design); the
conv classifier EXEMPTS wall-evidenced gaps (door wall_gap ≥ step/2 + cadence; rr24 F4: the
exemption AND its measurement respect the same bank/deep-prime fallback gate as the demux
side — bursty door wall gaps are delivery jitter) from fold_park/cap/ladder — bounded by
a 120s outstanding-pad HARDCAP that folds anyway with a loud admission (allocation safety
trumps sync; #60 never regressed) — and rule B's deadline is the order's REALISTIC playout
(mag + 15s, injection is instantaneous): an order that provably played out cannot be "the
same non-converging backlog" (the cross-event aliasing fix). PATRIOT-class real 30.8s steps
unchanged (in-cap, wall-evidenced → pad); HTTV pure-relabel floods still fold label-neutrally.
PART 2 — CORROBORATED RECOVERY RE-ANCHOR (g_recanchor, [PTV-RECANCHOR]): channels left with a
large STABLE R after input recovers (the corrector disarms >5s as implausible; ≤5s takes
~40min at 2ms/s) get a one-shot, health-gated, chunked base re-anchor (the [PTV-ANCHOR]
algebra: glue_off += step, ≤1s per 10s, budget |R0|×1.2, abort on any event) — ONLY when the
new UNEVIDENCED-DELETION provenance ledgers (U_a/U_v, measured at every erase engine from
event-time wall evidence, live even under PTV_NO_WALLEV) CORROBORATE it: R_pred = ΔU_a − ΔU_v
− Δcorr ≈ R within max(500ms, 10%). THE MANDATORY GUARD (aseam counterexample): a lone flowing
relabel pins R at the step forever while the wire is PERFECT — its erase was flow-evidenced,
U_a=0, R_pred≈0 ⇒ REFUSED (a naive "trust large stable R" would CREATE a desync). Engage
gates: |R|>1s, R stable ±100ms + NO events through a 300s settle window, slip=0, delivery
live, label health H (now published per track, g_rsx.hh_q10) within ±15%, 1800s cooldown.
rr24 F2: applied slew chunks are accounted across mid-walk ABORTS (Σapplied subtracted in
R_pred, reset only at COMPLETE) — a post-abort re-engage corroborates and walks only the
REMAINDER instead of being refused forever with a half-recovered channel. (Gate-only hook
PTV_RECANCHOR_TEST_ABORT_N forces one mid-walk abort after N steps, no event injected;
0 = off = byte-identical.)
Cross-stream conservation diag: one [PTV-WALLEV] line whenever the running A−V unevidenced
deletion imbalance moves >500ms (measurement only).
DOCUMENTED LIMITATION (F7): bank-armed / deep-prime channels (Fintech-class bursty
delivery) have wall evidence disabled BY DESIGN at every site — Part 1 is inert and Part 2
has no provenance to corroborate there (nothing measurable to act on): the deep-prime class
is out of scope for pre24.
GATES — MEASURED (flash+beep ruler, x264+fdk 1-rung, xcorr ground truth; +40ms = harness
baseline): smoke +40ms, 0 fires. storm1 (12 TEI bursts, 11min hands-off post window) POST
+40ms BASELINE via Part 1 alone — 0 erases (ev=ea=glue=0), 9 video + 13 audio gap verdicts.
Counterfactual (both kills): +8530ms baked (the disease; this run took the no-fold leg —
video-erase dominant, matching storm-diag's storm2nc prediction of −8.5s audio-late; the
historical eb2937cfff run took the conv-fold leg to −4.9s early — same disease, leg-dependent
sign). Part-2-only arm (PTV_NO_WALLEV=1, re-anchor live): bake −8398ms → 325s settle →
ENGAGE corroborated (pred −8057 = ΔU_a +4415 − ΔU_v +12473, tol 840) → 9 slewed steps →
ruler +40ms BASELINE (the owner-mandate arc, both actuator directions proven: pad and drop).
aseam1: wire +40ms throughout, R pinned +9800 forever, re-anchor REFUSED with pred=+0 (the
mandatory guard, live-fired). agap1 +40ms. PATRIOT 35.2s measured gap: verdict + door
acceptance + >10s mandate alert + 0 folds + POST +40ms. HTTV flood (42×90s flowing relabels):
all butt-jointed label-neutrally at LAYERA, ZERO misclassified as gaps, wire +40ms at 21min,
RSS 763→783MB over 22min (flat). mv 2×2 (4 UDP rulers): offsets steady +3..+6ms all 4 tracks,
0 corrector errors, 0 wallev fires. COMPOSITE ACCURACY BOUND (agapseam J=9.8/W=4.0 and the
Avivando J/2-boundary W=4.6): split arithmetic exact (erased+padded=J; splits logged
4291/5519 and 4950/5113), residual +320ms / +120ms = the SOURCE's audio PES-interleave
spread (this fixture's lavf mux: 245-350ms bursts; the pre-fix bakes were +5840ms /
≈half-step seconds) — production CBR TS with tight audio interleave bounds the residual
correspondingly; the leftover is sensor-blind (edit-neutral), same class as E3 but bounded
by interleave noise instead of J−W.
THREE IN-BATTERY FIXES (first storm battery caught all three live): (1) the bursty fallback
gated on d->autobank = an ELIGIBILITY flag (true on every single-input live channel) — split
was disabled everywhere; now g_bank_us>0 or PTV_PREROLL_MS≥4000. (2) corrupt-discarded and
DUKF-dropped video packets now stamp the delivery-arrival tracker — a TEI storm read as
delivery stalls, auto-bank escalated on a flowing transport and its armed bank disabled the
split mid-storm (rider benefit: corrupt storms no longer falsely arm AUTO-BANK). (3) W
subtracts cadence/2 not full cadence (unbiased under bursty PES delivery; full-cad
under-padded composites by half a burst period and under-measured U_v enough to refuse a
legitimate re-anchor corroboration at margin).
(#54 mux-death loud-fatal, startup sanity). Kill: PTV_NO_CONVCAP=1 reverts A+B+C as one;
riders: #54 has no gate (defense-in-depth), startup sanity PTV_NOVIDEO_EXIT_S=0 disables.
SYMPTOM (perception-glo-transcoder-1 2026-07-23 01:07 UTC): TV_Avivando_Nações — a
channel with recurring label-jump seams on a continuously flowing HLS→SRT→UDP relay —
grew 183GB anon-RSS in 52min and the kernel OOM kill took the WHOLE BOX down (systemd
OOMPolicy SIGKILLed the supervisord cgroup, 51 channels dark 8.4h). On-box ladder:
AGLUE steps +1.2s→2.5→5.0→10→21→42→84→172→347→+702s over 23min, every order
"left to the discontinuity layer (matches the shared-flush expected step — aresample
converges it)" = an UNCAPPED contiguous swr_inject_silence allocation (label-gap ×
48000 samples; a single 2^31-byte heap block was measured in the #60 repro). Verbatim
ladders on 3 boxes under pre21/pre22 (Rsbn cor-3 +2.6→145s survivable on 503GB;
Praise_TV glo-2 →328s); 22 channels show precursors, 4 are OOM-class. rc1 on identical
sources PARKED the step in the hs/hsres ledger (stable, ugly) — the pre15 #33 classifier
turned that parking into unbounded convergence pursuit.
MECHANISM: each seam's A-vs-V mismatch is routed to the audio content path by the
shared-flush handshake (registered expected step); the convergence never completes
before the next seam; the re-measured mismatch stacks the unconverged backlog into
each new order (~2× the last).
FIX — three layers in the AGLUE above-cap branch, ONE remedy (the pre20 LABEL-NEUTRAL
FOLD: glue_off_us -= step — door labels continuous, nothing reaches the resampler, the
sensor/corrector own any real residual), one loud [PTV-CONV] line each:
  A ADMISSION CAP (PTV_CONV_CAP_S, default 60s): a single accepted order above the cap
    is folded, never handed to aresample. THE 2026-07-18 Q5 MANDATE IS PRESERVED for
    in-cap orders: PATRIOT's 30.8s (the largest REAL convergence ever observed) passes
    with 2× margin, and an accepted convergence stays latency-UNBOUNDED while it
    SHRINKS — the mandate governed healthy-source convergences, which all realize
    instantly (hard comp); only the pathological ladder is refused.
  B LADDER ESCAPE: a NEW above-cap step arriving while an order is in flight (within
    2×order+60s of acceptance — injected silence plays out ~1× realtime through the
    delivery gate) whose magnitude is NOT SHRINKING vs the in-flight order is the
    ladder signature: the ENTIRE backlog folds, no bigger order is stacked. A recurring
    equal-size seam train folds too — by design: recurrence IS the chunk-seam channel,
    even when individual orders drain (one-shot events never see a second step).
  C SEAM-PARK: ≥3 fold-escapes (A or B) on one track within a rolling hour → every
    above-cap step folds immediately for the next hour (rc1-like parking, label-neutral
    and loud; entry/expiry logged; park folds don't re-count so the park self-expires).
FOLDED steps are ERASED at the door: no §2.4 pend_comp tripwire, no E5 pad-ledger entry
(a later matching backward step takes the normal RELABEL erase and nets the fold to
zero — treating it as a pad round-trip would drop content that was never padded), no
>10s mandate alert. NOT folded (exempt): pad_cancel and backward fill-resume overlaps —
they DROP our own inserted silence (no allocation; folding would bake it). exp_hit does
NOT exempt — the ladder's own orders carry the expected-step suffix.
RIDER #54 (mux-death loud-fatal, no env gate): a mux write error used to end mux_thread
with ZERO log lines — wire dead, process alive (the silent zombie), and the closed
delivery gate then freed every audio packet into the dead mux_q, removing all
backpressure (the #60 sustained-allocation enabler). Now: one [PTV-MUX] AV_LOG_FATAL
line (rung, stream, error) + exit(1) for supervised respawn. Measured (G5, connected-UDP
wire broken at t=25): FATAL + rc=1 at t=28; pre22 control = stats frozen, alive 75s+,
zero lines.
RIDER STARTUP SANITY (PTV_NOVIDEO_EXIT_S, default 300s, 0 disables): input packets
flowing (demux heartbeat fresh) but no video frame decoded since start parks the master
output thread BEFORE the stats block forever (zero log lines — the wedged-startup
shape). Now: [PTV-NOVIDEO] FATAL + exit(1) at the deadline. Master rung, single-input
live path only (the mv compositor never parks there). A dead source stays rw_timeout /
[PTV-REOPEN]'s job (the flowing check). NOTE (measured): an audio-only/no-video-PID or
garbage-video source already exits LOUD at open (~5-10s, buffersrc 0x0) — the state this
rider covers is probe-OK-then-never-decodes (startup vdec wedge, the Azorse futex class;
gate fixture = PTV_TEST_VDEC_STALL_AT_S=0, a new TEST-ONLY trigger-time override for the
pre21 stall injector).
GATES (fixture = seam_relay chunk-seam UDP relay; the `asym` mode — video +J, audio
+J+D per seam — reproduces the EXACT production entry lines: "paired flush: expected
audio label step +Ds registered … content path will APPLY it" → above-cap AGLUE with
the expected-step suffix → ">10s convergence in flight"; every gate carries a
PTV_NO_CONVCAP=1 / env-disabled / pre22-binary broken arm as the liveness proof):
G1 Avivando shape (routed +90s per 45s seam, 16min): CONTROL grew the PRODUCTION
LADDER (+90→+141.6→+411.7→+1221.4s re-measured orders, RSS 1.1MB→970MB and climbing,
async −1.9Mppm, dlvhold 21.8s) — FIX: 3 A-cap folds → seam-park at escape 3 → in-park
folds, RSS 181MB FLAT 15min, wire A/V dts spread ≤40ms to the end. G1b (routed +40s
per 30s): B ladder-escape fired AND the production ×2 re-measure reproduced (+40s
accepted → next order arrived +80s [1668 pkts shed] → A-cap fold); RSS 201MB flat.
G2 PATRIOT (+31s one-shot): pre23 vs pre22 LINE-FOR-LINE identical (accepted, mandate
alert, 0 [PTV-CONV], lipsync +13ms both) — the mandate is preserved. G3 (+45s
one-shot): the initial order ACCEPTED (mandate honored); this 1-rung cell then
self-degenerates (QSHED shed-gaps = secondary above-cap steps on BOTH binaries — the
pre22 control handed 57 of them to aresample) and pre23 correctly parked the train;
wire spread 25ms. G4 recurrence (PTV_SEAM_PARK_S=600 TEST override): entry at escape
3 → per-seam in-park folds → "seam-park expired — converging re-enabled" — full
lifecycle, RSS 187MB flat 20min. G5 #54: FATAL + exit rc=1 within 3s of the wire
break; pre22 control = frozen stats, alive 75s+, zero lines. G6 startup wedge
(PTV_TEST_VDEC_STALL_AT_S=0): [PTV-NOVIDEO] FATAL rc=1 at t=33 (30s deadline);
disabled control parks silently forever. G7: healthy = log-vocabulary identical +
per-5s output byte counts IDENTICAL to pre22; bursty stop/go = [PTV-BURSTY]/bank
engagement identical (bank target Δ4ms); p25 anchor fixtures F1/F2R re-pass (F1
lipsync decays to +3ms as the pre22 reference, F2R supersede path byte-same).
MEASUREMENT BOUND (reviewer-confirmed, rr23 F1): on fold/park channels read the WIRE +
the [PTV-CONV] lines — lipsync= includes the folded label divergence BY DESIGN (the
fold refuses the source's label motion; reviewer measured lipsync= +1,828,749ms at a
wire A/V dts spread of 80ms) and async= reads Mppm for the same reason. The rr23
`conv=` stats token quantifies it: appended only when a track's cumulative folded
label motion is nonzero (healthy lines stay byte-identical), integer seconds of net
folded motion, `P` suffix while SEAM-PARKED (timestamp-derived, never stale), e.g.
`conv=+141sP`. rr23 F5: seam-park expiry is logged eagerly (per fed frame, the owning
audio thread) so every park-entry line gets its matching expiry line even when the
seams stop mid-park.

(7v) PRE22 — lone-VIDEO-jump audio-anchor (the role-swapped D1 mirror; kill
PTV_NO_AANCHOR=1).
SYMPTOM (Fashion live 2026-07-22 13:21:42): a lone VIDEO label jump +5.520s whose
audio partner never crossed inside the pairing window was one-sided relabel-erased
(flush 41 pkts old=26 new=15 applied=−5.480 vid_err=−5.480, "partial flush (only
video crossed)") — video labels glued, audio untouched, NO registration, NO
expected-step handshake: the ev ledger takes the full −5480ms, R pins there, the
corrector correctly DISARMs (>5s implausible), and if the video content really
skipped, the wire is desynced by the jump amount with no remedy. ~0.5s of flowing
audio (old=26) also deleted. The pre21 D1 anchor only covers lone TRANSCODED-AUDIO
jumps; the video-trigger mirror fell through to the old one-sided path.
FIX (deferred, two-phase — the one deliberate design deviation from a flush-time
mirror): D1's discriminator (video position classifies NEW) is INSTANTANEOUS
evidence; the mirror's evidence — "the audio partner never arrives" — is only
provable at PAIRING-WINDOW EXPIRY, and an immediate shift+registration at the video
flush would destroy the genuine staggered pair the 3a INHERIT machinery handles
(Fashion 2026-07-20 10:14 class). So:
  SEED (at the lone-video flush): transcoded-video trigger + no audio crossing or
  pair state this window + audio flowed own-continuous + trigger jump FORWARD (R2
  mirror; backward lone flips — the ±11594s class — keep the doctrine-correct
  erase, wraps excluded) + trigger SETTLED at NEW (an intra-cycle jump+return never
  seeds) → each flowing transcoded audio stream gets a PROVISIONAL zero-offset leg
  (pair_prov=1, applied=0 — "audio didn't jump"): cont_eligible now KEEPS the
  flowing audio (the old=26 discard is gone), the 2d retro-correct skips seeded
  streams, aanch_pend (R3 mirror) keeps the pair state through the end-of-flush
  close, and R1-mirror stale-window expiry is the seed block's first act.
  VERDICT: a real audio leg crossing in-window CANCELS the seed (free — nothing was
  shifted) and the pairing machinery owns the event byte-identically; window EXPIRY
  un-crossed FIRES the anchor on the quiet path (ptv_aanch_fire, before
  demux_unwrap so the firing packet rides the shifted refs): audio re-based onto
  the video-defined timeline (corr = pair_vid_off = the FULL video delta) +
  ptv_pair_expect registration — the D1 handshake; the content path (#33/AGLUE +
  the #47 caps) judges the step, the demux never hard-commits to "real splice".
  The 2d refuse gates apply unchanged at the fire (120s route cap + label-health
  H): a refused anchor logs loudly and falls back to the pre21 one-sided erase.
MAGNITUDE BOUND (measured, F1 gate, +5.24s fixture): the registered backward step
is realized by aresample=async as BOUNDED SOFT compensation — ~2.1%/s (the
async=1000 slew), ≈ +22900ppm decaying to ~+1000ppm over ~3.5min for a 5.2s step;
no output hole, no swr starvation, slip stays 0, the #47-B tripwire never arms.
Content alignment (flash+beep ruler): PRE +32ms → POST +32ms on the fix arm vs
POST +5232ms on the PTV_NO_AANCHOR control. ev=ea after the fire → R decays
+229→0ms instead of pinning at −5199; lipsync stat +0ms (control −5199 pinned).
KNOWN BOUNDS (documented for review): (1) a LABEL-ONLY lone video restamp with no
return is INDISTINGUISHABLE from a real video-content skip at every layer — the
anchor converges content onto the labels, which for the label-only shape means
~step of real audio dropped (measured F2 gate: ruler POST −5168ms audio-early,
R reads +0 — label-blind; the pre21 control keeps the wire at +32ms with R pinned
−5199). An in-window return (≤5s label flip round-trip, the realistic transient
restamp) is SAFE — the return's 2a cancels the pending seed with zero side
effects (measured F2R gate: 0 anchor/0 expect lines, ev round-trips to 0, ruler
+32ms); a return AFTER the fired anchor leaves the created step standing until
operator action — sensor-visible at the return (R steps to ev−ea = +step). (2) a genuinely-paired event whose audio
leg arrives AFTER the window (>5s stagger): pre21 self-healed at the leg's own
erase; pre22's fired anchor makes that a ≤step residual — sensor-VISIBLE (R steps
at the leg, ev≠ea) and one-log-read attributable (anchor line → later audio 3b).
(3) copy-only audio (AC-3 passthrough) is never seeded (no content machinery to
apply the step) — its labels stay untouched, exactly the pre21 shape for that
track (the standing D1 copy-audio bound, unchanged). (4) gap-verdict compound
(rr22 finding 3, traced benign): a WALL-ABSENT staggered audio leg routed by the
§2.5 gap-verdict propagation bypasses the seed cancel (no flush, no has_aud —
the vcrossed debounce is 1s vs the 5s window), so the anchor still fires on top
of the AGLUE gap-pad. For a real splice the two are COMPLEMENTARY (the pad
restores label continuity, the anchor realigns content; pre21 left a permanent
step); for a label-only restamp it degenerates to the adjudicated bound (1).
(5) mv-only reopen residual: an anchor firing after demux_reopen_once rides the
preserved pair state — bounded ≤ the step; the rejoin glue folds or refuses it.

(7u) PRE21 — D1 lone-audio anchor fold + #24 PLL/corrector arbitration + [PTV-STALL]
heartbeats. Four commits: d1-fix merge (3cb74d8b4a + da218b1425, adversarial-reviewed
MERGE-READY), #24 (c98de627d1), heartbeats (6824e9b4e8), this docs/version commit.

ITEM 1 — D1 REGRESSION FIX (lone-audio video-anchor; kill PTV_NO_VANCHOR=1).
SYMPTOM (Grid_2x2 in3 live 2026-07-21 14:08, owner ear-confirmed): a lone AUDIO label
jump +1.344s flushed as a one-sided butt-joint (old=22 new=5 applied=−1.320, NO
"expected audio label step" line) → audio content 1.32s early permanent (R=+1322,
ea=−1320) + 22 flowing video pkts DELETED ([PTV-REANCHOR2] video-ahead +860ms).
Verified working on pre5 (2026-07-14: old=0 vid=+0.020, step +1.700 registered).
ROOT CAUSE: pre7 (77e7410e61) closed the borrowed-base false crossing that pre5 was
ACCIDENTALLY relying on for this shape — post-pre7 the flush fell to 3b (provisional,
no registration, video discarded via cont_eligible's pair_vid_defined gate).
FIX: deliberate video-anchor at flush time — lone transcoded-audio trigger + video
flowing own-continuous + video position classifying NEW against the trigger's bases
(+ rr-d1 fix round: R1 stale-window expiry first, R2 FORWARD-only trigger jumps, R3
pair_anchored survives the end-of-flush close ≤5s so a staggered video leg finds the
pair state, declines the #47-C hold, and 2a-flushes immediately).
KNOWN BOUND (reviewer-accepted, ARM-C): a genuinely-paired event whose video leg
arrives >500ms after the anchored audio flush bakes a pad-vs-erase residual ≤ the
step, sensor-visible. ONE-LOG-READ SIGNATURE: anchor line → video 2a flush → R step
with ev=−step. Closure of that residual rides ITEM 2 (#24). pair_anchored persists
≤5s (window expiry / 2a) — an independent same-window audio re-cross takes 3c
(butt-joint) exactly as before. Gates: 7-arm battery (ARM-A/B/C adversarial + main
fixture + PTV_NO_VANCHOR parity + clean-source + fx50 veto) all PASS, all wire-alive.

ITEM 2 — #24 MV PLL/CORRECTOR ARBITRATION (kill PTV_NO_PLL_YIELD=1).
MEASURED DISEASE (p24 gate-1): the mv audio-follow PLL and the residual corrector
share the graph-door actuator with opposing objectives — corr walked +655ms at full
slew (slip=0) while ΔR=−1ms and the PLL steer series read exactly −2ms/s from the
engage: the PLL trims back every µs the corrector realizes, 1:1 → mv ENGAGE→PARK
structurally unreachable, every engagement ends in an authority-cap DISARM.
FIX: the PLL YIELDS (af_steer_us integration + ACQUIRE drop/pad frozen; measurement
chain live) while THIS track's corrector is ENGAGED; resumes on PARK/DISARM; one
"[PTV-RSCORR] aN PLL yields/resumes" line per transition. BUMPLESS RESUME (8d6f4de4bb):
the PLL measures relative to a bias adopted at each yield-resume (bias += ema,
smoothing re-seeded) — without it the first post-PARK resume reads the corrector's
DELIBERATE walk as fresh misalignment and ACQUIREs it back (a structural ~12min
sawtooth exchanging the full step per cycle); when the PLL's pairing measure agrees
with R (real-content-gap case) the resume ema is ~0 and the bias is a no-op. ALSO
(owner-approved shape): a lifetime-authority-cap DISARM is now FINAL for the process
(perm_disarm, logged once) — 10s of failed trim must not re-walk the staircase
forever. GATE (b-yield, broken-shape fixture): ENGAGE R=+1391 → walk slip=0 → PARK
R=+1391→−17ms corr=+1452ms in 811s → "PLL resumes ... bumpless: adopted −1380ms";
post-PARK R flat −16ms, zero re-engage/ACQUIRE churn. CONTROL (+PTV_NO_PLL_YIELD=1):
the old disease byte-exact — corr walks +476ms while R stays +1358 flat (dR/dcorr≈0).
rr21 A1 (review fix round): the bias is a CALIBRATION of the PLL's label-domain
pairing miscalibration and any label-baseline redefinition strands it — the concrete
class: a TruBLU splice-RETURN backward jump relabel-erases and CANCELS the
miscalibration an erase-class walk encoded → av_offset returns ~0 while the bias
holds −walk → +walk PHANTOM the PLL would ACQUIRE within seconds (permanent
mis-alignment after a lifetime-cap perm_disarm). FIX: STALE-MARK + settled-window
RE-ADOPT (never blind-zero): ptv_pll_bias_mark at (i) ptv_rebuild_reanchor, (ii) a
per-frame watch on the demux label-edit ledger (g_rsx.ea_us — LAYERA persists,
absorber self-rebase, retro-correct) + AGLUE glue_off changes, (iii) the resume path
itself (adoption is now ALWAYS deferred — a DISARM-path resume can no longer adopt a
mid-transient sample, closing the mid-engagement-rebuild hazard). While stale the
PLL's actuators (acquire+TRACK) suspend, measurement runs; adoption at ≥128 flat
frames (~2.7s) or the 1280-frame hard cap (~27s). bias==0 un-forced marks no-op
(never-engaged tracks byte-identical).

ITEM 3 — THREAD-POSITION HEARTBEATS + [PTV-STALL] (always-on, reporting only).
CONTEXT (Azorse live wedge 2026-07-21 10:43:58; cor-1 1.0.0 survived the same source
event): vdec froze in a futex with video_q FULL and frame_q EMPTY — the log never
said WHERE. Now: vdec stamps q_recv/bank/send_pkt/recv_frame/hw_upload/fq_send +
wall; the stats owner (single-input master output thread / mv compositor) stamps its
loop points; demux stamps arrival+vq depth. The per-rung watchdog thread (different
thread, 500ms) reports "[PTV-STALL] vdec thread (inN) stalled Ns at <position>
(dec=, vq=, frameq=) — input flowing" when a stamp is >5s stale while the demux
stamp is fresh (<2s); rate-limited 60s/slot. LIVE-FIRED via TEST-ONLY
PTV_TEST_VDEC_STALL_S (the pre20 silent-zombie rule: no unfired diagnostics).
Reviewer notes carried (rr21, non-blocking): (1) on mv BOTH the compositor and the
master rung's output thread write the single OUT stamp — an output-thread stall can
be masked by a live compositor (UNDER-reporting only, never noise); give the
compositor sole OUT ownership (or a second slot) in a later pre. (2) a genuine >5s
graph/hwupload block under GPU load WILL print [PTV-STALL] — that is a TRUE POSITIVE
by intent (the NVENC-block class), ERROR-level, rate-limited.
Gate tables: analysis + per-cell logs in the session scratchpad (pre21-progress.md);
summary in PROGRESS.md.

(7t) PRE20 — REBUILD RE-ANCHOR (headline) + behavior-inert cleanup sweep + riders.
The last content pre before the v1.1.0 freeze. Three code commits, in order:
cleanup (parity gates bind to it alone), re-anchor, riders.

ITEM 1 — AFMT REBUILD RE-ANCHOR (kill PTV_NO_REBUILD_REANCHOR=1).
SYMPTOM (Azorse live 2026-07-20 10:54): an [PTV-AFMT] rebuild (format flap /
post-outage resume / ACHOP escape) inherited its audio base from carried state
— the transition duration leaked in as a ~1s residual (R +1021ms) the corrector
then walked for ~10min (599s). The source is A/V-synced at the change; the
residual is OURS. ROOT CAUSE (carried state enumerated): glue_off_us polluted
by broken-phase relabel-erasures; the swr-fallback next_pts free counter frozen
across the outage; a live corr trim sized against the dead mapping; a stale m_a
EMA blending pre-rebuild samples. FIX (three pieces):
 (a) ptv_rebuild_reanchor() at rebuild COMPLETION in audio_feed (ACHOP rebuilds
 complete through the same site): fresh AGLUE label baseline (no step
 classification across the rebuild), pad ledger + pending tripwire cleared,
 swr-fallback counter re-derived via ptv_anchor_next_pts() — the factored
 single copy of the [PTV-ANCHOR] birth formula (birth calls it too; the two
 can never diverge) — clamped FORWARD-only (mux invariant). CORR RETIREMENT
 DECISION (fix-round rr20 F1 corrected): retirement is a LABEL-NEUTRAL
 BOOKKEEPING TRANSFER — corr folds INTO glue_off (inj sum unchanged ⇒ door
 labels perfectly continuous ⇒ no backward step can arise at retirement),
 logged with the amount; a DWELL/ENGAGED/PARKED corrector falls back to ARMED
 (fresh full dwell, the §4 re-engagement rule) and the trim never
 double-applies because the (c) step below is sized by the MEASURED
 post-transfer R. THE FIRST CUT zeroed glue_off + corr outright — CONFIRMED
 BLOCKER (rr20, 3 sites): retiring a positive sum stepped the door labels
 BACKWARD by it → backward audio DTS → mpegts "non monotonically increasing
 dts" → mux_thread exits on first write error → DEAD WIRE, zombie process, no
 watchdog (flap222 died at 54.09s on rebuild-2, walk at 264.57s retiring corr
 +228ms, gap90 at 205.2s — ANY channel rebuilding twice died at the second
 rebuild). Zeroing glue was also WRONG in the balanced case: the sensor pairs
 glue against the demux edit ledgers (R = dm + E_v − E_a), so glue that
 mirrors ledgered video edits is label-TRUTH, not pollution — discarding it
 re-opened R by the ledger difference (measured: dm −261 / ev +821 → R +560
 baked).
 (b) m_a EMA re-seed — the rebuild joins the pre17 baseline-redefinition
 re-seed list (REANCHOR2 / ACQUIRE / slate-recovery); m_v deliberately NOT
 re-seeded (an audio-path rebuild does not move the slot's video mapping).
 (c) bounded residual step(s) INSIDE the rebuild discontinuity window only
 (defined precisely: 10s wall from rebuild completion; each fire needs a fresh
 ≥10-emitted-frame settle; MULTI-step with a ±5s TOTAL budget per window —
 fix round: a seam's video-side [PTV-DISCONT] ledger edit can land ~500ms
 AFTER a first one-shot fire and re-open R, measured on the flap fixture):
 |R| > engage band → glue_off += R (one WARNING per fire carrying the window
 total; dR/d(glue_off) = −1, the same door algebra as corr — verified against
 the sensor inj identity m_a = inj − h0 − slip on the fg path; pend_comp
 COMPOSED, not clobbered — rr20 minor). The rebuild is already an audible
 discontinuity, so the steps are free; glue_events++ hands the corrector a
 fresh dwell for leftovers. Outside the window no step can EVER fire
 (reanch_wc zeroed at expiry). A NEGATIVE step moves the door labels BACKWARD
 — it arms the MONOTONIC EMISSION GUARD (the mux must NEVER see a backward
 audio DTS, absolute invariant): frames whose output label does not exceed
 the last emitted one are DROPPED (the birth opts<0 rule, mirrored) until
 the labels catch up naturally — bounded by the step size, released with one
 WARNING carrying the dropped count; disarm is catch-up-only (a wall expiry
 would re-open the backward window). (c) is single-input/non-follow ONLY: on
 the mv audio-follow path the closed-loop PLL owns content alignment (it
 measures out_v−out_a directly and would re-track a base step — two actuators
 on one displacement); there (a)+(b) still apply and the pre17 ACQUIRE
 re-seed restores honesty within ~an acquire; mv-follow emission is already
 monotonic by the af_last_out clamp.
GATES (fix-round rr20 F2 battery — every cell WIRE-LIVENESS-asserted: output
still being written at kill time, ffprobe duration == cell duration − startup
(floor runs−15s), stats lines to the end, zero muxer non-monotonic errors;
8/8 cells PASS, controls included; fresh 70xx ports, pid-scoped kills;
pre20fix-item1.sh):
 (i) synth flap p20_flap222 (30s stereo → 5.1 → stereo, continuous ts; 5.1 not
 7.1 — ADTS cannot carry channelConfiguration>7, tick-in covers the real 7.1
 class): pre20 = 2 rebuilds, label-neutral retirements, residual steps +261ms
 (rb1) and +560ms (rb2 — the MULTI-step design earning its keep: rb2's window
 total includes the seam's late video ledger edit), lipsync=+0ms on ALL 48
 samples, wire alive 96s (the pre-fix cut died HERE at 54.09s on rebuild-2);
 pre19.1 control AND kill control: lipsync +0→+261ms→+821ms compounding
 residual (IDENTICAL histograms 12/15/21 samples — kill parity exact), both
 liveness-PASS (the no-reanchor path never had the blocker).
 (ii) outage-resume p20_gap90 (60s stereo / 90s NO audio packets / 60s 5.1
 resume): pre20 = sensor `--` through the outage, resume rebuild + ONE +821ms
 step 4ms after it, 59×+0ms (2 in-window transient samples), the fixture-loop
 seam's SECOND rebuild folds the carried +821ms with NO step needed, wire
 alive 211s (pre-fix died at 205.2s on that second rebuild); pre19.1 control
 = +821ms FLAT (34 samples; the corrector would walk it ~10min — the live
 Azorse class at magnitude). NEGATIVE controls (recorded): p20_dead90
 (all-XOR) and p20_chop90 (every-3rd XOR) produce ZERO decode errors on this
 source class (demux discard / parser drop) — no rebuild fires, both builds
 +1ms after heal; ACHOP-triggered rebuilds covered BY CONSTRUCTION (same AFMT
 completion site; pre19 #46 gate stands) — an ACHOP-reaching local fixture
 for this class is an open fixture gap, noted.
 (iii) birth parity: [PTV-ANCHOR] birth line identical (first_audio-h0=+8ms,
 h0=5781ms) across pre20/ref/kill; the item-2 single parity cell's audio ES
 byte-identical.
 (iv) corrector interaction (p20_walkflap, test-scaled dwell 60s/quiet 30s,
 TESTWALK 5000µs/s capped 300ms at t=30s, FRESH ports — the first run was
 port-collision-contaminated): ENGAGE R=+300ms → corr steered to +229ms at
 the flap; rebuild logs "corr +229ms retired into the base ledger (door
 labels continuous)" — the fold keeps the realized trim (real content
 alignment), corr → 0, corrector re-dwells, NO second engage; ONE +251ms
 step (the measured post-fold residual); wire alive 326s (the pre-fix cut
 died HERE at 264.57s — the AWE parked-corr class); post-rebuild stats
 lipsync flat −298/−299ms = the capped synthetic walk turned into a real
 offset by the step (the documented TESTWALK artifact: corrector-read
 R = −299 + walk(+300) ≈ 0, quiet).
 (v) kill PTV_NO_REBUILD_REANCHOR=1: zero re-anchor lines, lipsync histogram
 IDENTICAL to the pre19.1 control sample-for-sample, liveness PASS.
 (i-tick) tick-in 100s: no AFMT fires on the combined 0004-tolerant build
 (capture decodes continuously as 7.1); lipsync +0ms all 48 samples BOTH
 builds, liveness PASS both — broken-phase parity clean.
ITEM 2 — CLEANUP SWEEP (behavior-inert; separate commit, gates bound to it).
Dead code removed (each provably unreachable or write-only): g_vout_us (mv,
write-only since the probe era), RsyncSense.n_in (assigned once, never read),
DemuxArgs.splice_ref_v (declared, zero uses), AudioState.nopts_stamped
(write-only pre19.1 counter), ptv_qsnap() + its two PTV_DIAG call sites
(QSNAP-era probe of the CLOSED v0.9.8 feed-drop investigation), g_vindbg +
[PTV-VINDBG] lines + the PTV_VINDBG env (self-described TEMP pre13 probe;
investigation closed with the governor trust gate). Demoted: "[PTV-SWRDELAY]
sensor armed" INFO→PTV_DIAG (slip-probe investigation closed pre11; the
periodic readout was already DIAG-only). KEPT deliberately: DlvGate.st_dropped
(write-only but marks REAL non-blocking copy drops — future stats-token
candidate), [PTV-HDBG] (env-gated test hook), [PTV-START]/[PTV-H0]
(DIAG-gated), estimator [PTV-CLOCK] lifecycle lines (legend-documented). No
TESTWALK/TESTHS/TESTNOISE chatter exists outside their envs (verified).
STATS-LINE AUDIT: every single-input token (frame/fps/time/dup/pd/drop/
corrupt/async/dlvhold/dlvforced/vdlvhold/vdlvforced/wucr_buf/wucr_rho/hs/
hsres/cushion/fqhw/bank/cf/decim/acor/lipsync/corr) and every mv token
(dup/drop/dlv*/acor/inK:qdrop/corrupt/pd/sv/sk/skres/lipsync + corr) verified
live-wired; NO always-zero/dead tokens found, nothing removed. corr= present
when armed on both printers; acor= conditional >0; ACQUIRE-line backoff=
visibility is the rider-(c) fix. Full format (every token, units, when
present) documented in analysis/ptvencoder-usage.md §"Reading the stats line"
— parseable by sync_check.
GATES (pre19.1-ref vs cleanup-only binary): single 65s cinestar UDP cell —
audio ES BYTE-IDENTICAL across ref/ref/cleanup, video md5 differs even A/A
(x264 nondeterminism, the pre18 control), event-sequence diff == exactly the
demoted SWRDELAY line (A/A floor 0); mv 2x2 60s — A/B event diff == A/A floor
(birth-trim count digits) + the 4 demoted SWRDELAY lines, dup=0, stats shape
identical; tick-in broken-phase 40s — audio ES BYTE-IDENTICAL, silence-hole
count identical (0/0 over the first 35s), AFMT/ASTAMP/ADEC counts identical.

ITEM 3 — RIDERS (one batch commit).
(a) rr191 F3: [PTV-ASTAMP] extrapolation carry INVALIDATED across a demux
 REOPEN — demux_reopen_once stamps per-input g_reopen_wc; the audio thread
 consumes the edge and drops dec_ts_carry (a fresh join must never be stamped
 pre-outage-continuous).
(b) -t IMPLEMENTED (house-clock output media time; was parsed-and-ignored).
 The cadence owner (single master rung / offline rung 0 / mv compositor) sets
 g_t_stop at -t of emitted output; every demux (incl. the mv reopen-retry
 loop) treats it as EOF → stop pulling → the proven file-EOF flush/teardown →
 clean rc-0 exit. Final duration ≥ -t by the buffered residue (-t bounds the
 INPUT pull). PLACEMENT: -t is an OUTPUT option (OPT_PERFILE|OPT_OUTPUT) — it
 must come AFTER -i, with the output options; a -t found BEFORE -i logs one
 WARNING ("-t before -i is ignored") — fix round rr20 F5, was a truly silent
 ignore and ffmpeg users expect input-side -t. The parse line confirms
 consumption of the output-side form. Smoke: -t 20
 file cell exits clean in 3.7s wall, 30.4s output (offline queues hold ~10s);
 -t 30 LIVE UDP cell exits rc 0 at 31.3s output (live residue = the ~1.3s
 cushion). Every future gate cell can now self-terminate.
(c) rr19 finding 3 (cosmetic): ACQUIRE line prints backoff= only while
 g_acq_backoff is enabled (disabled builds read "backoff=0" as armed-at-0);
 line bytes unchanged when on.
(d) vist-null hygiene + C2 partial-hold simplification: NOTE-AND-SKIP — the
 partial hold is already factored (ptv_disc_partial_hold, pre17 R3a, window
 cap + capacity guard), vist reads are null-guarded, no "simplify later"
 markers remain. Nothing genuinely simple left.
(e) ceiling-mirror gate cell added to the gates/ collection (p20-ceilmv.sh):
 the #51b anti-starvation ceiling exercised on MULTIVIEW (2-up, TESTHS
 staircase + PTV_NO_HSTICK_FILTER churn + capped TESTWALK, CEIL_MIN=2
 test-scaled): PASS — ceiling ENGAGE on BOTH tracks (a0 R=+299ms, a1 +304ms
 "starvation ceiling 2min ... dwell never completed"), ZERO plain dwell
 engages (the churn starves the dwell, as designed), event-storm disarms
 between — the single-input (C) shape reproduced on mv.

(7s) HOTFIX pre19.1 — broken-phase audio "ticking" (Azorse open-during-broken-
phase; the #38 follow-up). SYMPTOM: on the Azorse broken-7.1 capture the pre19
combined build (0004 lavc + #38 hook) played 21ms of audio + ~107ms of silence
per 128ms — a metronome tick (live capture 200 holes/min, local repro 450/min,
both ~1 hole per 128ms audio PES). ROOT CAUSE (measured): the defect window is
OPEN-during-broken-phase. lavf's find_stream_info probes with its OWN decoder,
which the #38 by-name hook never touched → strict probe rejects every frame
("channel element 1.0 is not allocated" ×294 at open = the probe, not runtime)
→ "Could not find codec parameters"/sample_rate=0 → the mpegts AAC parser
still SPLITS the 6-frames-per-PES payloads, but with no sample_rate avformat
cannot compute parsed-frame durations → frames 2..6 of each PES arrive at the
decoder with NO pts → the audio_push NOPTS drop rule (1.0.1, mux-wedge guard)
discarded 5 of 6 decoded frames. 1-in-6 surviving 21ms frames + aresample
silence fill = the tick, exactly. FIX (fftools-only, g_adts_split default ON):
 1. ptv_find_stream_info(): per-stream {tolerant_ch_alloc=1} dicts into
 avformat_find_stream_info at BOTH open sites (open_input_thread +
 demux_reopen_once) — the probe gains the runtime's tolerance, params resolve,
 avformat stamps every split frame. The option goes into EVERY stream's dict,
 not audio-only: lavf's try_decode_frame indexes options[] by the stale
 "first stream still missing params" loop variable, NOT pkt->stream_index
 (demux.c:2937) — measured on the fixture: audio-only dicts left the aac probe
 strict because it was opened with the VIDEO stream's dict. Unknown-option
 safe (dict leftovers are ignored; stock lavc = strict probe as today).
 2. [PTV-ASTAMP] backstop in audio_thread: a decoded frame with no
 best_effort_timestamp is stamped by sample-count extrapolation from the
 previous stamped frame; the carry is INVALIDATED on any decode error (the
 garbage-tail class the NOPTS drop rule protects against) and on decoder swap,
 so only contiguous clean decode is extrapolated. One-shot WARNING on engage.
KILLS: PTV_NO_ADTS_SPLIT=1 reverts both pieces (= pre19 ticking) — the name
is historical (from the pre-diagnosis brief): the parser SPLITS fine either
way; the env gates the tolerant-probe + ASTAMP fix, not any splitting.
PTV_NO_TOLERANT_DEC=1 gates the #38 runtime hook AND the probe opts (= full
strict pre-#38: flood + silent-but-alive track; rr191 note: ASTAMP stays
armed under it — moot, strict broken-phase decode yields no clean NOPTS
frames and healthy streams never produce them).
GATES (tick-in.ts = tsp capture of the live broken phase; 5ms-block −45dBFS
hole detector, ≥20ms holes, first 3s/last 1s excluded): FIX = probe flood 0
(was 294), params found, ONE tolerant qualification line per decoder instance
(probe + runtime), ticking GONE — 53 scattered content-shaped holes/60s
(20–105ms, no periodicity) vs the source's OWN content floor of 108/60s and
rms −19dBFS (the fixture carries corrupt-packet bursts and real silence; the
literal ≤5/60s target predated measuring the source floor). ASTAMP backstop
covers the residual un-stamped class (engaged only while the probe fix is
absent/killed). KILL cell PTV_NO_ADTS_SPLIT=1 = 294 flood + 453 periodic
~100ms holes/60s (pre19 reproduced); PTV_NO_TOLERANT_DEC=1 = 3328 strict
errors, audio dead, video flowing (pre-#38 reproduced). HEALTHY parity
(cinestar 65s UDP cell, fix vs both-kills): output SIZE-IDENTICAL with
IDENTICAL hole map (113 content-silence holes at identical positions) and
zero probe/tolerant/ASTAMP lines both — the healthy probe path is untouched.
fx51 corrector cell re-run green (see LOCKED SET note below).

(7r) BROKEN-AAC BATCH — pre19: three items (#42 / #46 / #38), one commit each.
(#42) swr_convert SIGSEGV on a dead audio path at EOF. SYMPTOM: process crash
on the broken-AAC awe/Azorse chaos capture (pre11 crash report 2026-07-16:
SIGSEGV KERN_INVALID_ADDRESS at 0x3ab8 in swr_is_initialized inlined in
swr_convert, swresample.c:722/:732). ROOT CAUSE (measured, fixture-reproduced
byte-for-byte): fault address == offsetof(SwrContext, in_buffer.ch_count)
dereferenced through NULL — the v0.9.17.1 dead-path NULL guard covered
audio_feed only; the audio_thread EOF/death flush still called
swr_convert(a->swr, ...) unguarded, and a track whose path init FAILED at open
(undecodable broken-AAC phase: use_fg==0, swr==NULL, AFMT retry pending)
crashed the moment the stream hit EOF or died. FIX: guard the flush; plus AFMT
rebuild hardening — the rebuild configures swr/graph from a->dec while the
CONFIRMING frame is what gets fed next, so a decoder-context/frame divergence
(broken-AAC per-frame reconfig) could feed a frame with fewer channels than
the configured input layout into swr_convert (reads through nonexistent plane
pointers); mismatched frames are now dropped and detection re-arms.
GATE: all-XOR-corrupt-audio Azorse capture as file input — pre18 exit 139
(fresh crash report, identical signature), pre19 exit 0 clean EOF; also
re-proven on the strict-lavc broken-71 TS run (init-failed track to EOF).
(#46) [PTV-ACHOP] post-storm audio-chop stuck-state escape (g_achop,
default ON). SYMPTOM (Azorse class, sensor-soak byproduct): a corruption
phase that NEVER ends sustains repeated self-shed/erase events and the slot
warbles/chops until a process restart; pre18 #49 backoff tamed the ACQUIRE
churn but not the stuck decode->graph->swr LATCH. FIX: per-track 10s windows
in audio_thread; chop = decode-error rate >= PTV_ACHOP_ERRS_MIN/min (60) OR
self-shed rate >= PTV_ACHOP_SHEDS_MIN/min (120), sustained >=
PTV_ACHOP_SUST_MIN minutes (3) -> FULL audio-path rebuild (decoder swap via
the new adec_swap — factored from the ADECWD reopen —, graph+swr teardown,
0.9.17.1 AFMT impossible-seed so the path re-forms from 5-frame-confirmed
clean params; anchor/pts preserved; counts as an afmt-rebuild corrector
event). One WARNING line per attempt; rate-limited PTV_ACHOP_RELIMIT_S (600)
per track — a permanently-broken source cycles quietly instead of chopping.
PTV_NO_ACHOP_REBUILD=1 kills (byte-inert; detection not even sampled).
GATES (deadaudio recipe, every-3rd audio pkt XOR 0x55, looped tsp/UDP):
pre18 = indefinite chop, 208 [PTV-ADEC] errors/180s, zero escapes; pre19
(test-scaled SUST_MIN=1, RELIMIT_S=90) = escapes at t=50s and t=140s (exactly
the rate limit), and on a mid-run switch to the clean feed the errors stop
instantly, the impossible-seed [PTV-AFMT] rebuild fires (-1Hz (null) 0ch ->
48kHz fltp 7.1) and output audio resumes (RMS -23dB, zero >=0.5s holes).
(#38) TOLERANT AAC DECODE for the Azorse broken-7.1 class — lavc half in the
NEW v2 patch 0004-aac-tolerant (branch aac-tolerant off master; libav*
features are SEPARATE patches per the pre19 owner directive), app half here.
SYMPTOM: broken phases emit 7.1-signalled AAC-LC with a CPE-first element
sequence; strict lavc rejects every frame ("channel element 1.0 is not
allocated" — 467/467 pkts on the 2026-07-15 capture) while VLC/FAAD play it.
LAVC (0004): decoder private option tolerant_ch_alloc (default OFF =
byte-identical): an element the positional mapper cannot place is mapped by
its own type/id (existing allocation for that tag, else allocated on demand,
bounds-checked SCE/CPE/CCE/LFE + MAX_ELEM_ID). HARDENED per owner directive
(the same error fires on plain corruption/parser desync, which must never be
decoded as audio): PERSISTENCE-BEFORE-TRUST — the SAME unexpected element
pattern (ordered (type,id) additions) must repeat over 3 consecutive
fully-parsed frames before any tolerated frame is released; qualifying frames
decode (windowing state stays continuous) but are discarded as errors exactly
like the strict path; any pattern change restarts qualification; tolerance
covers ALLOCATION only (payload parse errors keep failing frames through the
existing paths); output planes of absent elements are silenced (no
uninitialized-buffer leak into a downmix). GA path only; ER/USAC untouched.
APP (this patch): ptv_adec_opts() sets the option BY NAME via av_opt_set on
the decoder priv context at both audio open sites (initial + adec_swap) — no
compile-time dependency; against a stock lavc the option is simply absent and
decode stays strict (verified: strict flood, dead track, clean exit).
GATES: corruption fixture (per-frame VARYING bogus element ids, 7046
target-site rejections) = tolerant releases NOTHING, identical to strict;
one-off bogus element (LFE[9], exact "not allocated" site) = rejected
identically both modes (md5-equal outputs); positive fixture
azorse-broken71-ts.ts (GENUINE Azorse audio re-encoded stereo, ADTS
channel_configuration precisely rewritten 2->7 via PES-aware ES walk —
reproduces BOTH live log signatures) = released from frame 3, front-pair PCM
SAMPLE-EXACT (md5) vs the true stereo decode from the first released frame;
clean streams md5-identical option ON vs OFF and patched vs unpatched
(option OFF); ptvencoder end-to-end on the broken TS (combined build):
init-fail -> "pattern persisted 3 frames" -> [PTV-AFMT] -1Hz->48k/7.1 rebuild
-> output audio RMS -33.7dB, zero silent holes, clean exit. The 2026-07-15
VLC reference WAV did not survive the scratchpad wipe; the sample-exact
front-pair identity is the (stronger) replacement gate. NOTE: broken phases
only produce audio on builds carrying patch 0004; without it behavior is
pre-#38 (silent track, AFMT self-heal on source recovery).
LOCKED SET (final stock-lavc pre19 binary vs pre18-ref, all new envs at
defaults): mir2 = full CONTENT-EXACT escmp MATCH (p18 a1 == p19 b2 — the
pre18 gate's own verdict class); tb30 = no 3x3 escmp match (pre18 A/A
precedent 0/10) but component-exact cross pairs (video ES+pts EXACT in one
pair, audio ES+pts EXACT in two) and evseq differences 10-13 lines vs the
SAME-BINARY A/A floor of 11 (all startup scatter: ANCHOR drop counts, LAYERA
flush 63vs64 pkts, EMPTY wall digits); g2 = audio ES+pts EXACT in EVERY pair
incl. A/A, video differs identically in A/A, evseq cross 12 == A/A 12; clean
TruBLU (trublu-20260313-fresh, 30min file cell) audio ES BYTE-IDENTICAL
across p18/p18-rerun/p19 (89c9d0bc...) with video md5 differing even
p18-vs-p18 (x264 file-cell nondeterminism — the control that isolates it);
fx51 corrector cell (TESTHS 40:15 + capped 300ms TESTWALK, dwell 60s/quiet
30s) line-identical: armed -> ENGAGE R=+300ms -> PARK +300->-17ms corr=+313ms
in 232s, 0 hs-step holds BOTH binaries (pre18 published +300->-16/+312/230s);
kill cell PTV_NO_ACHOP_REBUILD=1 on the corrupt feed 150s = ACHOP 0 with 186
ADEC errors flowing; zero [PTV-ACHOP]/divergence lines in every clean cell.
fx50's crafted two-PID jump+gap sender did not survive as an artifact — its
behavior class is covered by mir2's full MATCH (the #50/#33 flush machinery
path) + the pre18-identical event sequences above; noted for the reviewer.

(7q) LIVE-DEFECT BATCH — pre18: five items, one commit each, kill-switch each.
(A) GAP-VERDICT vs LAYERA ONE-REMEDY INVARIANT (task #50; the AWE_Plus +2.38s live
defect 2026-07-19 14:44). SYMPTOM: lipsync stepped to +2385ms flat at a source
audio cut. ROOT CAUSE (live log sequence): stream-2's +2.421s jump armed a LAYERA
cycle at t; stream-1's +2413ms audio GAP verdict landed at t+42ms (aresample pads,
verdict propagated); the armed cycle flushed at t+520ms with applied_offset
aud=−2.389/vid=0.000 — ONE source event (an upstream cut: flowing labels on one
PID, wall absence on the other, the AWE shape) got BOTH remedies: the verdict's
pad AND the flush's relabel-erase. FIX (g_glueveto, three parts):
 1. VETO: a gap verdict landing while a matching cycle is ARMED-but-unflushed
 (magnitude within 150ms + armed within 500ms + the jump's from/to domain
 brackets the gap's labels within 2s — a wrapped/corrupt-dts jump in a different
 domain never matches, the Fashion class) DISBANDS the cycle: ptv_disc_cancel()
 releases every buffered packet unrebased in DTS order (last_sent_dts advances
 like the normal path), the jump stays in the labels on every stream, and each
 stream's own content machinery pads it (the gap is the evidence the content is
 genuinely missing — the pad is the right remedy everywhere). The gap stream's
 own continuity ref advances too, so neither stream re-arms a cycle.
 2. INVERSE guard: a verdict landing within 500ms AFTER a matching flush is
 SUPPRESSED (PtvDiscBuf.fl_wall/fl_delta_us stamped at every audio-moving flush)
 — the step falls to the discontinuity layer, which erases it consistently with
 the already-flushed sibling. One event, one remedy, in either ordering.
 3. E5 NET (second net for orderings the veto keys miss): LAYERA-flush label
 shifts are published per track (g_flush_relab_step/wc); a shift matching an
 OPEN pad-ledger entry is that pad's RETURN leg erased at the packet layer
 (invisible to AGLUE — the labels arrive already-shifted) → counter-applied at
 the graph door (glue_off_us −= pad; async hard-drops the inserted silence;
 §2.4 tripwire armed on the drop; corrector glue_events freeze).
KNOWN BOUND: a THIRD dense audio stream whose matching jump arrives flowing
after the veto window gets its own cycle/erase (3-audio channels; no live
precedent — noted for the record). PTV_NO_GLUEVETO=1 reverts all three.
(B) CORRECTOR HS-TICK EVENT FILTER (task #51a; AWE dwell starvation, live
2026-07-19). SYMPTOM: with a +2380ms flat bake standing, the corrector never
completed a dwell — on pulldown/decim channels house_skew ticks ±1 video tick
(~33ms) every 10-17s forever (bursty: tick trains for ~1-2min, then 1-5min
quiet), each crossing of the cumulative-50ms edge reset the dwell and fed the
storm counter → re-arm/storm-disarm limit cycle; the live shape was "nibble
+60ms per lucky quiet window, 10min holdoff between" (15:07 window: ENGAGE,
corr +59ms in 30s, storm-disarm at 15:12:59). R measured flat +2380..+2384
through every tick = the ticks are benign cadence noise, not lineage events.
FIX: magnitude-filter the hs event EDGE — a step ≤ 1 tick + ¼ tick (~41ms at
29.97, 50ms at 25fps; always < the 2-tick event bar) is absorbed into the
snapshot silently (no dwell reset, no storm count); larger steps stay events.
(Not purely a relaxation: at 50fps the 1.25-tick bar = 25ms, so a 2-tick 40ms
step is now an event where the old cumulative rule needed 50ms — intent-
consistent, ≥2 ticks is always an event.)
All other named events (LAYERA, verdicts, AGLUE, reopen, AFMT, glue, ledgers,
bank) keep full event status; the §4.3 continuous R-stability re-anchor
remains the actuation safety, untouched. PTV_NO_HSTICK_FILTER=1 reverts.
(C) ANTI-STARVATION CEILING (task #51b; the legacy-0007 PLL_HARD_CEILING 60min
+ PLL_STUCK |baseline|>2s & drift<50ms pattern, sized to the certified
sensor). Recovery belt under (B): whatever event class churns, a channel whose
R has stayed LARGE (>engage band) and FLAT (the §4.3 criterion against the
span's own reference — live AWE: R +2374..+2385 over 28min qualifies) for
≥15min total while the dwell never completed (resets and storm holdoffs
INCLUDED — the span runs through ARMED/DWELL/DISARMED; the 10min storm holdoff
deliberately does not block it) ENGAGES anyway with one WARNING line. The
flatness requirement is load-bearing: any R move beyond max(40ms, R/4)
restarts the span, so a genuinely churning R can never ceiling-engage.
Sensor-invalid, delivery-dead and implausible R close the span (they still
block). Event feeds are re-snapshotted at the ceiling engage (a stale-snapshot
entry from a long DISARM would read accumulated deltas as instant events).
Authority/park/disarm semantics of the ENGAGED state are unchanged — a
ceiling engage steers under the same 5s/10s caps and freezes on the same
events. PTV_NO_RSCORR_CEIL=1 reverts; PTV_RSCORR_CEIL_MIN (minutes) tunes.
(D) PER-STREAM DELIVERY WATERMARKS (pre17 (B) KNOWN OPEN, owner-approved;
owner mandate: af-independent transport, single input AND mv, auto-sized).
SYMPTOM: on a MIXED rung (loudnorm'd transcoded AAC ~3s late + copied AC-3
~0s) the §7.5b hold and its auto-size were keyed to the shared a_dlv_dts_hi
= the LEAST-delayed stream, so the slower track rode the wire late by its
whole chain latency (measured +843ms single-loudnorm, +6.6s triple; live
Cinestar was clean only because video pipeline ≈ loudnorm latency —
coincidence, not design). FIX: DlvGate tracks a per-output-stream delivered
watermark (registered at first delivery, staleness-stamped per delivery);
the video hold's release key (dlv_a_hi_key) is the MINIMUM across streams
delivering within the last 2s — video waits for the SLOWEST LIVE audio
stream, on single input and mv alike (mv slots share one gate per rung: the
key becomes the slowest live slot). A stream silent >2s is EXCLUDED, so a
dead AC-3 track (or dead mv slot) can never hold video beyond that window —
the §7.5b audio-death escape/disarm stays keyed on the AGGREGATE
a_hi_change_wc (fires only when ALL tracks are silent, unchanged). The
pre17 (B2) cap auto-size now measures against the same slowest-live key, so
the escape cap sizes to the slowest chain. SINGLE-audio channels read a
min over one stream == the old aggregate (identical code path; review-verified
via mir2 content-exact). Multi-track UNIFORM channels change key max→min —
bounded by the interleave phase (~one audio frame), benign but not byte-equal.
>PTV_DLV_MAX_AS (16) gated audio streams: extras stay unkeyed = pre17 posture
(fail-open). Gate (cinestar mixed rung, single
loudnorm, local x264 cell): pre17 wire = AAC median +1080ms late / AC-3 +16ms;
pre18 = AAC +240ms (in band) / AC-3 −760ms — the copy now LEADS by the
latency spread, which is structural: §7.5a releases audio on the ENCODE front
(a delivery-keyed audio hold would close the forbidden deadlock cycle), so
the fastest stream leads once video waits for the slowest. Early copy is
bufferable/benign; the defect was the late transcoded stream. Audio-death
gate: AC-3 PID killed mid-run → no video stall (fps flat 25.x, zero
watchdog), stale exclusion took it out of the key within 2s.
(E) MV PLL ACQUIRE LIMIT CYCLE (task #49, pre-existing). SYMPTOM: on
audio-erase-class corruption an mv slot re-anchors ±277ms every ~12s forever
(audible warble until restart). ROOT CAUSE (code-confirmed): an erase-class
phase presents the PLL a FLAT ±step offset that FLIPS at each erase — flat
defeats the v0.6.22 noise-adaptive threshold (pll_dev is an EMA of |off−ema|
jitter; a flat step reads dev≈0) AND the 1.0.1 3-consecutive-window sustain
(the step is genuinely stable >2s), so every flip is a textbook "stable large
offset" and acquires at exactly the 12s refractory rate; each acquire's
drop/pad is itself the next flip's perturbation. FIX: repeated-ACQUIRE
BACKOFF — each ACQUIRE within a 60s window doubles the acquire threshold
(level +1 per acquire, −1 per acquire-free 60s, cap ×32 under the existing
1.5s absolute cap); after 2-3 storm acquires the bar outgrows the corruption
step and the storm converges (TRACK, the refractory and the 1.5-tick floor
untouched; a legitimate isolated acquire pays one doubling that decays within
a minute). ACQUIRE line gains backoff=N. Mechanism fixture-gated (synthetic
±300ms square-wave storm via PTV_PLL_TESTNOISE_MS on an mv pair) + clean-mv
no-regression; LIVE ACCEPTANCE = the next Azorse-class erase event (a
faithful local repro of the corruption class is impractical — declared per
the brief). PTV_NO_ACQ_BACKOFF=1 reverts.
(gates, 2026-07-19/20, all local x264/tsp cells) —
(A) fx50-gapjump (flowing +2.421s jump arming LAYERA + wall-absent +2.421s
gap 200ms later, the live ordering): pre17 = one-sided flush aud=−2.400 →
lipsync a0:+2400ms flat (live signature reproduced); pre18 = cycle DISBANDED
(armed 205ms ago), both steps padded, lipsync a0:+0ms a1:+0ms;
PTV_NO_GLUEVETO=1 reproduces pre17 line-for-line (kill parity).
(B) fx51-clean + TESTHS 1-tick walk + capped 300ms TESTWALK (test-scaled
dwell 60s/quiet 30s): filter ON = zero hs-step holds, ENGAGE → PARK
R +300→−16ms (corr +312ms in 230s) THROUGH the churn; kill-control = 3
hs-holds → event-storm DISARM, corr +0ms, no engage in 480s (the live
starvation shape); 2-tick (80ms) steps still reset the dwell (4 holds).
(C) ceiling (CEIL_MIN=2 test-scaled) under unfiltered churn: fired at ~2min
three times across the run (storm-disarms between; corr nibbled
0→+60→+181ms, one WARNING each — under the production-default (B) filter
this cycling does not arise, (B) parks instead); churning-R control
(uncapped 50ms/s walk) NEVER ceiling-engaged (ended implausible-R disarm).
(E) mv 2-up, ±300ms flat-step storm flipping every ~30s (TESTNOISE_P=1400):
19 acquires (PTV_NO_ACQ_BACKOFF control) vs 12 (backoff, oscillating levels
1-2) over 240s×2 tracks; clean mv pair 0 acquires on BOTH builds.
LOCKED SET: fashion dj4/5/6 verdicts identical to the rr17 baselines
(wall-jitter digits only); fx33 mir2 = full CONTENT-EXACT escmp MATCH
(pre17 a1 == pre18 b3); tb30/g2/trublu-300s = content-exact (event
sequences line-identical, per-half ES exact in cross pairs) — pre17 A/A
itself is start-phase byte-nondeterministic on these replay fixtures
(0/10 same-binary escmp matches on tb30), so byte-equality is judged only
where A/A supports it, per the rr16/rr17 review precedent.
TEST HOOKS added this pre (never set in production): PTV_RSCORR_TESTHS
(triangle-staircase hs churn read only by the corrector's event detector)
and PTV_PLL_TESTNOISE_P (TESTNOISE square-wave half-period, frames).

(7p) MV COMPLETION PRE — pre17: sibling-slate sensor artifact fix + af-independent
mv transport (task #48) + MV CORRECTOR ARM. Three work items; the corrector-arm
SHIP decision is soak-gated (grid soak verdict) — implemented and fixture-gated
here, merge is the owner's call.
(A) "SIBLING-SLATE SENSOR ARTIFACT" (grid soak finding 1, 2026-07-19,
arm-blocker) — ROOT-CAUSED FROM THE BOX LOGS (Grid_2x2 00:25-01:10, PTV_DIAG
was on) as something else entirely: the readings were TRUE and the slate was
innocent. Measured sequence: (1) mid-slate readings were FLAT ±6ms (00:37-
00:42 — a live 4-up with slot2 slated reads true); (2) sync_check then put the
grid in a RESTART LOOP (00:42:31, 00:48:51, 01:00:58, 01:07:18 — ~6min apart);
(3) EVERY restart-with-a-dead-slot birth banks the LIVE slots' backlog (the
compositor preroll wait runs its full 3s timeout; the one-shot v0.9.13 trim
fires, but the video_q compressed backlog re-decodes into hold.q right after —
box: occ 25→110 within 10s of tick 0), the occupancy servo then drains the
excess at its ±2% authority = a ~20ms/s content slide for ~3min (md decimation
0.5/s, REANCHOR2 birth storm h0 +~1s in ticks 19-33), and the per-slot audio
follow CANNOT track a 20ms/s slide (PLL acquires throttled 12s-refractory/
~400ms steps + TRACK ≤10ms/s — box: acq #1..#12, applied −853→−2773ms over
3min) → every live slot ran a REAL 150-240ms audio-late transient per restart
([PTV-AVSYNC] offset −160ms concurs; the 00:46 oracle +69ms sampled AFTER
convergence). The lipsync= token faithfully measured it; the restart loop made
it look like a stable slate-correlated drift.
FIX (three parts, at the cause + at the instrument):
 1. mv BIRTH-TRIM WINDOW — for the first ~20s the startup trim is a window,
 not a one-shot: excess over the primed target is dropped-oldest SILENTLY
 (never servo-slid at 20ms/s for minutes; the backlog is disposed of within
 the join seconds). mv-only (single-input deep-prime/AUTO-BANK retention
 untouched); PTV_NO_MV_BIRTHTRIM=1 reverts.
 2. m_v EMA RE-SEED on REANCHOR2 and on slate-recovery REANCHOR — an h0
 re-anchor REDEFINES the slot's mapping baseline; blending pre-shift EMA
 samples in is a stale reading (birth fixture: −185ms EMA-diluted ghost),
 and re-seeding makes a GENUINE post-shift displacement (#24's shape) show
 immediately, not masked.
 3. m_a EMA RE-SEED on a PLL ACQUIRE (the audio-side mirror: af_applied jump
 + content drop/pad = a one-step mapping redefinition; without it R decayed
 a stale −2.2s for ~2-3min after the acquire had already fixed reality).
 The acquire remains a corrector dwell-reset event.
Fixture (late-joining-slot 2x2 = the local restart-with-dead-slot): pre16.1
reproduces the box signature exactly (REANCHOR2 storm, acquire cascade, R peak
−139ms decaying ~6min, player-visible offset −100..−166ms STILL desynced at
+6min); pre17: backlog disposed in the 20s window, R honest and |R|<50ms
within ~60s on the resident slots, player-visible offset ±5..30ms by ~2min.
Mid-run slate cells (STOP 600s) read flat ±8ms on BOTH builds — per-slot
independence was never broken; the soak's mid-slate readings were true.
BELT (corrector, part of (C)): birth slate-mask — every slot starts masked
until its first display (a NEVER-arrived slot previously never set the mask:
`stale` requires last_fresh_us>0), so the finding-1 shape can never engage the
corrector even unfixed. Mid-run slate cells (STOP 600s) read flat ±8ms on BOTH
pre16.1 and pre17 — per-slot independence was never broken.
(B) AF-INDEPENDENT MV TRANSPORT (task #48; owner mandate 2026-07-19: the wire's
A/V interleave alignment must be invariant to any -af latency, on single AND
multi input, auto-sized, never per-channel config): the §7.5b early-video hold
is ARMED ON MULTIVIEW (fold of the t48-mv-vdlv fix branch). Root cause of the
grids' dlvhold=0-since-07-13: the fleet loudnorm rollout (~3s one-pass fill)
made every mv audio track wall-LATE — the §7.5a gate holds EARLY audio only, so
it read dlvhold=0 (starved, working as designed) and the wire carried video
~2-3s ahead of audio with labels intact; mv had no closing mechanism. Slots
share ONE gate per rung: a_dlv_dts_hi keys the hold to the LEAST-delayed slot's
audio (fleet-uniform loudness chain ⇒ small per-slot spread bounds the residual
skew; a single dead slot cannot wedge video — any flowing track advances the
high-water, the audio-death escape needs ALL tracks silent). v_birth_flow lets
mv video flow at birth (mv audio anchors at first DISPLAY, so the §7.5a
count==0 birth rule misfires there). mv stats line gains vdlvhold=/vdlvforced=.
ACCEPTED METRIC FLIP (owner-decided): a buffering-af mv channel's buffering
moves from the audio gate to the video hold — dlvhold reads 0 and vdlvhold
~1-3s; wire, latency and RAM equivalent, but fleet dlvhold health dashboards
change meaning on mv.
(B2) VDLV CAP AUTO-SIZE (owner addition): PTV_VDELIVERY_CAP_MS (6s) was a
per-channel tuning knob for >4s audio chains — mandate violation. The
escape/age cap now AUTO-SIZES to 1.5× the measured audio-chain lateness
(EMA of v_enc_dts_hi − a_dlv_dts_hi per video drain, sampled only while audio
is actively delivering so an outage can never inflate the escape timer),
floor = the env/6s default, ceiling 12s (PTV_VDLV_CEIL_US, the CUSHION_MAX
philosophy). Env kept as override-floor only. [PTV-VDLV] logs resizes.
Gate (uniform-audio, triple-loudnorm ~6.9s lateness, single input): pre16.1
fixed cap = vdlvhold pinned 6.0s + vdlvforced storming + wire +635ms; pre17 =
one birth escape/re-arm, cap auto-sized 6.0→10.3s, wire −40ms.
KNOWN OPEN (surfaced by the mandate's own gate, PRE-EXISTING — pre16.1 reads
identically): a rung with MIXED per-track lateness (loudnorm'd transcoded AAC
+ un-normalized copied AC-3) is STRUCTURALLY invisible to the §7.5b hold and
to this auto-size — the shared per-rung a_dlv_dts_hi high-water is the
LEAST-delayed stream (the AC-3 copy, +8ms aligned), so the AAC track rides
the wire late by its net lateness (measured: +843ms single-loudnorm, +6.6s
triple; identical on pre16.1). Closing it needs per-STREAM delivered
high-waters keyed on the MINIMUM with staleness exclusion (else one dead
track wedges video — the exact trade the mv arm avoids) — an owner design
decision, deliberately NOT half-shipped here.
(C) MV CORRECTOR ARM: the pre16 `if (a->multiview) return;` hold in
rscorr_update is removed. Arming prerequisites, all landed here:
 - per-INPUT delivery liveness (§3): rscorr_delivery_dead reads the steered
   track's OWN input's arrival watermark (new Input.v_arrive_wc, stamped by
   that input's demux; g_v_arrive_wc stays as the any-input aggregate for the
   single-input starvation detectors). Rung-wire watermarks stay per-RUNG
   deliberately — one dead rung anywhere holds the whole channel (§3 gate
   rule), that is not an any-input smear.
 - SIBLING-SLATE FREEZE (finding-1 defense-in-depth over the (A) sensor fix):
   compositor maintains g_mv_slate_mask (bit per slot, set at slate onset /
   cleared at recovery); rscorr_event_active returns "sibling slate" while any
   bit is set — no mv track may engage during the exact condition (A) showed
   can contaminate readings; recovery re-runs the 3min quiet window.
 - stale-track watchdog re-homed: the pre14 body moved to
   rscorr_stale_watchdog() (ptvencoder_audio.c), called by BOTH cadence owners
   — single-input master rung (unchanged strings) and the mv compositor (1s),
   where it never ran (passthrough rung loops return early; port-doc §6's
   named prerequisite).
 - mv stats line gains corr= (shared pre14 builder, aK: prefix forced; absent
   while quiet); per-slot event edges already resolve per-slot since pre16
   (epoch/shed/gov/LAYERA/pair-expect by dbg_in; REANCHOR2 bumps its slot's
   epoch — now live-consumed).
(rider) per-input always-on `[PTV-RSYNC] inK R= ev= sk= occ= [SLATED]` summary,
one compact line per input on mv (owner-floated; the soak forensics that used
to need PTV_DIAG). Fix round: throttled to one round per 30s (reviewer V6 —
~11.5k lines/day on a 4-up instead of ~35k).

(7p FIX ROUND, rr17 review 2026-07-19 — same banner, second commit):
R1 MV INPUT EOF PERMANENCE (confirmed defect, owner-rejected behavior): any
av_read_frame error (rw_timeout expiry = the >=30min-outage class) exited the
demux thread permanently — slot slated forever, g_mv_slate_mask bit latched,
corrector held mosaic-wide forever. Fix: live mv net inputs REOPEN-RETRY
forever (bounded 1..5s backoff): close the dead ctx (its udp socket must
release the port — a leaked socket's circular-buffer reader would steal the
datagrams from the re-bind), reopen with a COPY of the original format opts,
validate the stream layout (count + consumed-stream codec types) before
swapping; resume rides the proven <rw_timeout recovery machinery (slate →
recovery edge, re-seed, fresh dwell — V10). [PTV-REOPEN] lines. AudioState's
AVStream* replaced by owned codecpar/timebase copies (the ADECWD reopen must
not dereference a closed ctx). Single-input and file inputs keep EOF = end.
SEMANTIC NOTE: a live mv NET input now NEVER exits on read error — an mv
channel ends only by signal (the production posture: supervisord SIGTERM) or
by file/single-input EOF. Fixture cells that relied on sender-EOF teardown of
mv runs must timer-kill (the gates harness was updated accordingly).
R3 FASHION CLASS closed (three pieces):
 (b) THE LOAD-BEARING FIX — corrupt-packet LAYERA poisoning: the corrupt
 discard lived only in demux_dispatch, DOWNSTREAM of the LAYERA machinery, so
 a corrupt packet's garbage dts fed jump detection, FALSE base recording,
 sib_jump stamps and continuity refs before being thrown away. Fashion live
 (20:05:45.733): a corrupt audio packet with a wrapped dts (7869470123 ≈
 87438s → post-unwrap −8005.7s = exactly the video's post-jump domain)
 classified NEW against the video's fresh bases, transitioned the un-crossed
 audio, and the 72ms flush rebased it +11594s — the one-sided cycle B, the
 permanent avoff and the async grind all descend from that poisoned
 classification. Fix: corrupt-flagged packets are discarded (counted, via the
 existing dispatch path) BEFORE demux_unwrap/LAYERA. Replay fixture
 fashion_dj4 (opposite ±11594.4s legs + TEI'd wrapped-dts poison packets)
 reproduces the live signature on the unfixed build (poisoned cycle-A
 "shared" flush aud=+11594.4 on un-crossed audio, avoff parked +72254s) and
 reads clean post-fix.
 (a) BOUNDED HOLD-UNTIL-DRAIN (owner rule): the pre16 one-shot 500ms partial
 extension repeats while the matching sibling jump is known and its leg
 absent, capped by the 5s pairing window from cycle open + a capacity guard;
 PTV_DISC_CAPACITY 256→512 so the window is reachable (256 would ENOSPC-flush
 at ~3.3s at Fashion's ~77pkt/s). Gate fashion_dj6 (return legs 1.3s apart):
 pre-fix releases one-sided at the single extension; fixed build collects the
 sibling leg into the SAME cycle → SHARED flush, avoff→~0.
 (c) AGLUE PLAUSIBILITY CEILING (review-recommended): a label step the
 tripwire REFUSED (parked slip > its 2s authority) is no longer pursued —
 the parked remainder is relabel-erased into glue_off (butt-joint; sensor inj
 accounting automatic), one ERROR line; the channel stays watchable instead
 of grinding aresample at max rate forever (Fashion's −73Mppm for hours).
 PTV_NO_AGLUE_CEIL=1 reverts.
F2 PTV_RSCORR_TESTWALK_CAP_MS (TEST-ONLY): the walk saturates at the cap, so
the corrector can steer the synthetic bake to 0 and PARK — the mv
ENGAGE→steer→PARK happy path becomes demonstrable (TESTWALK alone is
cancelled by the steer at equal rate and never re-enters the park band).
ADVISORY closes: [PTV-RSYNC] inK throttled (above); cor-2 dlvhold=1361ms
datum RECONCILED — cor-2's deployed /opt/scripts/ptvencoder.sh contains no
loudnorm (rollout never reached it): cor-2 mosaics run the legacy chain
(audio early → dlvhold ~1.4s), live-transcoder grids run loudnorm (audio
wall-late → dlvhold 0). Both consistent with (B)'s mechanism; finding-2's
"pre4/5/6 regression" theory stays falsified.

(7o) GLUE CLASSIFICATION LIVE-INCIDENT FIXES — pre16, task #47. Two deployed-
pre15 incidents (The_Word_Network/cor-3, Fashion/live-transcoder 2026-07-18)
exposed three defects in (7m)'s classifier; all three fixed, incident shapes
fixture-reproduced and flipped, glueclass + pre16 gates re-run.
DEFECT A (TWN, ordinary/high-incidence): the rr15 §2.5 propagation guard
tested video's packet AGE at verdict time (≤ min(2s, wall_gap/2)) — after a
whole-program 10s outage where video resumed 2ms BEFORE audio, video's own
resume packet satisfied it → GAP mis-verdict propagated → audio LAYERA leg
killed → video's +10s jump flushed PARTIAL one-sided → R=−10s baked flat
(corrector correctly disarmed implausible). Fixed: propagation now requires
video to have PROGRESSED THROUGH the gap — ≥ one video packet per 80ms of
gap (min 3) arrived since the audio stream's last packet (new per-stream
gap_vsnap of the demux vpkt counter), plus the 2s liveness belt. A
whole-program outage yields ~0-5 resume packets and falls through to the
shared LAYERA flush (the pre14 path, which handles it perfectly), in EITHER
resume order.
DEFECT B (Fashion, exotic/catastrophic): the §2.4 tripwire had NO authority
clamp — an insane routed verdict (+11594s, see C) parked slip at +8798s and
the tripwire synthesized ~2800s at the swr boundary, pinning the channel at
async for hours. Fixed: synthesis authority = PTV_GLUE_TW_CAP_US (2s — every
legitimate hard-comp verdict realizes instantly; the largest real one ever
routed, PATRIOT 30.8s, realized); beyond it: NO synthesis, one ERROR line,
corrector freeze, verdict retired.
DEFECT C (common root): the PARTIAL flush release applied a one-sided
re-base with no classification — manifestation (a)'s partial=1 path, never
reached by (7m)'s rules. Two-part fix, both evidence-based and fail-safe to
pre14:
 C1 ROUTE CAP: a flush mismatch beyond PTV_GLUE_MAX_ROUTE_US (120s) is
 REFUSED (per-stream butt-joint + loud line) regardless of label health —
 Fashion's opposite ±11594s jumps computed a +23188s "mismatch"; magnitude
 IS decisive out there (no source A/V misalignment reality exceeds minutes;
 4x headroom over PATRIOT). Applied at the 2b/3a routing pre-scan and the
 2d retro leg.
 C2 PARTIAL HOLD (brief option (i), bounded): when a flush would release
 with only one media type crossed, offset > EPS, and the MISSING sibling
 type shows a KNOWN jump of matching magnitude within the pairing window
 (new per-input LAYERA-detect + gap-verdict stamps) that has NOT yet
 participated in the event window, hold the cycle ONE extra 500ms so the
 sibling leg can cross into the same cycle and the flush runs SHARED. If it
 still doesn't cross: release as pre14 + loud WARNING. Option (ii)
 (retro-apply to the sibling) was REJECTED as unsafe — the sibling's jumped
 packets may already have dispatched, so a retroactive wrap_off shift
 injects a second opposite step at the graph door; option (iii) reduces to
 today's release for a leg that never crossed. The hold is inert on every
 pinned partial fixture (gate-1/tb30: the sibling already participated —
 pair_vid_defined / pair_has short-circuits).
Gates: FX-TWN (10s whole-program outage, video-first resume by ~25ms) now
shared-flushes identically to pre14, no propagation, no partial one-sided
re-base; FX-FASHION (opposite ±11594s double jump, video to negative dts)
refuses the route (cap), no tripwire synthesis, both legs butt-jointed,
oracle tail ≈0; G1/G2 genuine gaps still propagate; glueclass G9 locked set
+ G10 byte gates re-run green vs pre16.

(pre16.1) mv stats readability, owner-directed 2026-07-18: the per-slot sensor
reading moved INSIDE each inK: group (`inK:.../lipsync=+10ms`) instead of the
separate combined `lipsync=a0:...` token — the mv line already keys per input,
so the reading belongs with the slot's other fields. New shared builder
ptv_stats_lipsync_in() (same R arithmetic; multi-track slots joined '|';
absent when the input has no sensed track). Single-input line untouched.
Log-format-only change; no behavior delta.

(7n) MULTIVIEW SENSOR PORT — pre16, task #45 items 1+2. NORMATIVE DESIGN =
analysis/ptvencoder-mv-sensor-port.md (owner-approved 2026-07-18 with all
five §11 questions resolved to the doc's recommendations). Every
(input-slot, audio-track) on a 2/4-up mosaic gets the SAME certified sensor
single-input has — mv desync becomes measurable (#24 RAV/RSBN audio-early
birth and #27 audio-only-outage resume misanchor become instrument-visible;
this pre MEASURES them, fixes are later rounds). The one structural insight:
the sensor's audio half was already per-(slot,track); only the video half was
scalar and every mv block was an explicit `!multiview` gate. The port:
(a) RsyncSense re-shape: mv_ema/mv_wall/ev_us become per-slot arrays
(PTV_MAX_INPUT), + n_in + a_in[] track→slot map; single-writer-per-field
relaxed atomics unchanged (compositor owns mv_*[k] on mv, master rung = slot
0 on single input; slot's demux owns ev_us[s]). g_rsx.n_a = n_audio ALWAYS
(was 0 on mv).
(b) Compositor per-slot video publish at the sk-measurement/DISPLAY site:
m_v[slot] = EMA[mv_tick_us(tick) − disp_src] per house tick, dup/residence
holds included (single-input dups-included rule), exact-rational axis, τ≈30s
divisor verbatim; published only while `last[k] && !stale` → a slated slot's
tracks read `--` (freshness = the outage signal). REANCHOR2 excursions are
MEASURED into m_v then cancelled through the h0-shifted audio side —
residual mismatch is exactly what R must show (#24's suspected shape).
(c) mv gates deleted: the audio sensor block + pre11 slip probe + pre15
realization tripwire run on mv (one `!a->multiview` removed); `inj` now
mirrors the PATH-DEPENDENT graph-door bus (single/non-follow: house_skew;
mv follow: af_steer_us; glue+corr both paths) so R reads the residual and
dR/dcorr=−1 holds per track on both paths. The tripwire is the sensor
block's only non-passive resident on mv (deliberate — closes the row-22
silent hole); PTV_RSYNC_SENSE=0 remains the kill for sensor+tripwire, both
modes.
(d) LATENT INDEX BUG FIX: demux ea_us publish keyed by DEMUX-LOCAL j
(identity on single input; on mv input 1's first track posted into ea_us[0])
→ g_rsx.ea_us[d->aglobal[j]]; every input now publishes (rsync_pub →
rsync_slot).
(e) CORRECTOR HELD OFF ON MV (mandatory, owner Q1): one-line
`if (a->multiview) return;` at the top of rscorr_update() — before the port
mv was inert only by accident (rs_ma_seed never set); without the hold the
fleet-default-ON corrector would actuate on grids with no soak. CorrState
stays OFF, corr_us stays 0 ⇒ bus term + inj term never fire ⇒ mv
byte-inertness. Removal site = the mv corrector-arm pre, which must also
re-home the clock.c stale-track watchdog to the compositor (unreachable on
mv — passthrough rungs return early) and wire per-input liveness
(g_v_arrive_wc + rung watermarks).
(f) Stats/DIAG parity: lipsync=/corr= builders extracted to shared helpers
(ptvencoder_legend.c; single-input line TOKEN-IDENTICAL — the video term
indexes a_in[ki]≡0 there). mv stats line gains ALWAYS-ON per-slot
`lipsync=a0:+3ms,a1:--,...` (aK: prefix forced; owner Q2) + `acor=` global
sum (per-track detail stays on [PTV-ADISC]/NBS lines; owner Q5); corr=
deliberately absent while the hold stands. Governor telemetry re-homed
per-input (Input.gov_gpps/decl/on; globals stay as the input-0 alias —
single-input DIAG t= string unchanged, owner Q4); mv [PTV-DIAG] per-slot
segment gains /gpps=M/D/gov=G (the governor ran blind on mv, rr13).
Startup `[PTV-RSYNC] tracks: a0→in0 …` map line (mv only).
(g) Per-slot event feeds wired for the ARMING pre (consumed then, exercised
by the sensor soak now): REANCHOR2 fires bump the slot's house_disturb epoch
(REUSED, not a new atomic — owner Q3: house_disturb is consumed only by
corrector snapshots, PLL acquire event-ungated since v0.6.18, so the bump is
inert while the hold stands); g_shed_wall/g_shed_cnt re-homed per-input
(Input.shed_wall/shed_cnt; globals stay stamped as the any-input aggregate
for the catch-up governor) — AGLUE self-shed notes + the corrector's
quiet-window/governor feeds read the track's OWN input, so slot B's
shed/governor no longer annotates or freezes slot A. Corrector snapshots/
event-edge read ev_us[dbg_in]. Remaining any-input smears (g_v_arrive_wc,
rung wire watermarks) are explicitly the arming pre's §3 scope.
Known floor: a 25-in-29.97 slot's residence sawtooth EMA-averages to a small
stable offset (≤ ~half tick) — documented noise, far under the 80ms engage
band; soak-verification item, not a defect. Gates run: MG-B1 single-input
byte-identical to pre15 (audio ES+apts content-exact); MG-B2 mv rung outputs
byte-identical PTV_RSYNC_SENSE=0 vs 1 on verdict-free fixtures; MG-B3
corrector-hold proof under injected per-slot R (readings move, zero
[PTV-RSCORR] activity); MG-1/2/3 per-slot independence + storm/glue
isolation; MG-4 stats-line grammar (single-input token-identical); MG-5
per-slot flash+beep oracle agreement; MG-6 #24/#27 shaped fixtures RENDERED
by the instrument (measurement, no fix expected).

(7m) GLUE CLASSIFICATION — pre15, task #33. NORMATIVE DESIGN =
analysis/ptvencoder-33-glue-classification.md (owner-approved 2026-07-18 with
all five §7 questions resolved to the doc's recommendations). A
classification/ROUTING fix on the existing pre4–pre7 glue machinery — the
flush decision tree, AGLUE verdicts, pair-expect handshake and absorber all
stay; what changes is which OWNER each one-sided audio-glue event class routes
to. One revert: PTV_NO_GLUECLASS=1 (wholesale). The five closures:
(d) GAP-VERDICT PROPAGATION (§2.5, demux_unwrap): the gap discriminator's
verdict was invisible to LAYERA — the disc buffer saw the same >1s step,
armed, and its flush BUTT-JOINTED the gap the discriminator just preserved
(fixture: 8s audio-PID-null → oracle +7986ms audio-EARLY; rr14-A4's 4.6s bake
= same chain). Now an audio-only, wall-absent, VIDEO-FRESH gap also advances
the disc buffer's continuity ref: no cycle, no flush — labels carry the gap
to AGLUE, which pads (PATRIOT-proven path). Video-fresh guard: after a
whole-program outage whose first resumed packet is audio, video's wall ref is
stale too → no propagation → today's LAYERA shape (fx-att-u900/b80 pinned).
(b1) PAD ROUND-TRIP CANCEL (§2.2 rule 3a, E5 pad ledger): every unregistered
forward GAP verdict opens a ledger entry {step,wall} (4 slots, 120s TTL); a
backward step matching an open pad (|step+pad| ≤ max(80ms, pad/4)) is the
pad's RETURN leg → APPLIED (aresample drops the pad's inserted silence),
never relabel-erased (rr14 A3: +150/−150 pair left a REAL −150ms bake). The
newest open entry is published per track so the demux §5.A.2 absorber (which
otherwise erases sub-1s backward steps before AGLUE sees them — the actual A3
erase site) declines the return leg and lets it flow to AGLUE's match.
(b3) LATE PAIR-EXPECT MATCH: a registered step whose TTL expired still
consumes on a VALUE match (±[-250,+500]ms of a >500ms step is the real
collision guard; a deep bank legally out-lives any fixed TTL — review-2 F1).
PTV_PAIR_EXPECT_TTL_US env override (TEST ONLY, G6).
(a) EVIDENCE-QUALITY REFUSE (§2.3, ptv_disc_flush): NEW per-dense-stream
label-health H = windowed EMA of Δdts/Δwall over ~30s (quiet path only;
healthy ≈ 1.0 ±5%, PTV_GLUE_HTOL_PCT tunes). Before a flush routes a >500ms
A-vs-V mismatch to the content path (2b/3a stamp + 2d retro), unhealthy H (or
a <3-packet new base during a fresh wild window) → REFUSE: per-stream OWN
butt-joints (the pre-pre4 posture, owner call Q1), loud [PTV-GLUE] REFUSED
line, refuse ledger + disturb_epoch bump (corrector freeze). Magnitude cannot
discriminate — PATRIOT's 30.8s was REAL (healthy H routes it unchanged);
Azorse's +31.078s was flood noise faithfully executed as a ~31s pad.
§2.4 REALIZATION TRIPWIRE: every non-erase verdict (GAP-pad / FLUSH-APPLY /
pad-cancel / above-cap stand-aside) arms pend_comp; if the pre11 slip probe
still parks near the verdict size 2s later (hard comp is instantaneous by
design — expected NEVER on forward, the G7 witness for backward >1s drops),
synthesize the parked remainder at the swr boundary (swr_inject_silence /
swr_drop_output — the resampler's own primitives, not a second actuator) +
WARNING + glue_events bump (corrector freeze). Steps >10s get an operator
ALERT line but stay UNBOUNDED (invariant mandate, owner call Q5).
(c) NBS STARVATION — §3: the demux corrupt-discard dropped every
corrupt-flagged packet on ALL streams but counted video only; a corrupted
audio phase (~46 pkt/s, Azorse broken-7.1-AAC class) starved the track
SILENTLY upstream of audio_q (thread blocked in recv; ADECWD structurally
blind — wd_pkts never advances; restart-only). Part 1 UNCONDITIONAL (even
under the kill): per-track acorrupt counter + rate-limited [PTV-ADISC] line +
acor= stats field. Part 2 OPT-IN (PTV_NBS_FILL=1, owner call Q2 —
observability first): while the track's packets arrive-and-discard with
nothing decoded >2s and video alive, the demux sends a FILL sentinel per
quantum (zero-size flagged pkt on audio_q — never counted as a packet, so
ADECWD cannot churn); the audio thread synthesizes stamped silence at the
expected next graph-door pts (labels dense, delivery alive, sensor valid ≈0,
corrector held off via the fill_active freeze). First real frame = resume
anchor: forward remainder GAP-pads; backward overlap is dropped (our own
synthesized silence — never erased). Tracks BORN into a broken phase stay
dead until real frames arrive (0.9.17.1 AFMT retry owns that).
(b4) DUKF observability (owner call Q3: accept + log): the resume/escape
drop-count lines promoted PTV_DIAG → always-on (arms only on ≥1s video jumps
— rare); no compensation this round.
CORRECTOR HANDOFF (§5): refuse → disturb_epoch; fill_active → event-active
"nbs silence-fill" (R is synthetic-flat on a filled track); pad-cancel and
tripwire synthesis → glue_events. Structural ownership of gap-shaped events,
pad round-trips, healthy-source routed mismatches and starvation phases moves
to the glue; the corrector keeps external/unknowable residuals only.
DEVIATION from the doc (flagged): §5 rule 4 asks the tripwire synthesis to
post an E_a ledger edit; implemented as a glue_events freeze WITHOUT the R
shift — the synthesis completes the resampler's own label-declared
compensation (slip→0 makes the sensor self-consistent), and a ledger post
would permanently offset R by the synthesized amount on a path expected never
to fire forward. Revisit if G7-class syntheses ever fire in production.
(Adversarial review rr15 BLESSED this and the other three declared
deviations.)
rr15 FIX ROUND (same pre15, second commit) — three CONFIRMED reject-grade
findings, all wire-reproduced by the reviewer, fixed and re-gated:
R1: the §2.5 video-fresh guard was a flat ≤2s bound — a whole-program
relabel delivered with a 1.3-2s stall and an AUDIO-first resume passed it
(video's last packet is exactly stall-old) → one-sided split, −2.6s bake
(fx-rr15-a2). Fixed: video must have flowed DURING the audio's absence —
video_last ≤ min(2s, wall_gap/2).
R2: the E5 pad ledger appended EVERY unregistered forward pad, including
E3-corroborated REAL-gap pads, which have nothing to unwind — a
coincidentally-sized both-stream backward relabel (In-Touch shape) then
"cancelled" against one and deleted 405ms of real content (fx-rr15-a3, the
AWE fleet class). Fixed: only FLOWING (splice-suspect) pads enter the ledger
— gate on wall_gap < step/2 + arrival-cadence EMA (new glue_cad_us: EMA of
nonzero fed-frame wall gaps = the PES-burst period; a real gap's absence
rides on top of one cadence).
R3: the F2 secondary refuse rule (<3-packet base during a wild window)
fired on HEALTHY channels — a benign sub-2s delivery stall closes one H
window at r≈0.47 = WILD, and a genuine Curiosity-ordering event 30-40s
later was REFUSED (−747ms baked, fx-rr15-a1b2). Fixed: WILD is DIRECTIONAL
— only flood-direction wildness (r > 1.5) arms the flood-recency window;
stalls read r < 1 and no longer count. (The primary EMA rule was verified
SOUND at the margin — 3.5-4% wobble still routes.)
F9: the NBS fill under-filled 30-37% (int-truncated 4-frame quantum vs the
≥100ms+jitter sentinel cadence) → +14.5s resume step after a 40s phase.
Fixed: synthesize the wall time actually elapsed since the previous quantum
with sub-frame remainder carry (clamped 2s/quantum).
Cosmetics folded: dead nbs_resume field and the never-read g_nbs_fill_st
atomics removed; the PTV_NO_GLUECLASS wire-vs-log-parity caveat documented
(F7). rr15 advisories F4 (tripwire realized-check is optimistic; fails open
to pre14) and F5 (~−2%/event H bias at flood cadence only) accepted as
known bounds, no code change this round.
supervisor (task #44, the owner's PLL lineage). NORMATIVE DESIGN =
analysis/ptvencoder-corrector-design.md (owner-approved 2026-07-16 with §9
resolutions folded in). Gated on the sensor soak CERTIFICATION (2026-07-16,
cor-3): oracle agreement Δ12–21ms on real excursions, human-verified in both
signs, NTSC 24h flatness 0/0/0.
WHAT: when input is healthy and the certified pre9/pre11 sensor's per-track R
(`lipsync=`, + = audio early) dwells outside an 80ms dead band for 5min stable
+ 3min event-free with delivery provably live, steer R→0 through the resampler
— the pre3 graph-door steer bus gains a fourth term (corr_us), proportional
R/30s slew-clamped to 2ms/s, PARK at |R|≤20ms held 60s (trim retained). A trim
safety net under the fast event path (the AGLUE/LAYERA escape-bake class:
JLTV +42.9s, Azorse +467ms), NOT a controller — authority is deliberately too
small to paper over a glue failure (per-engagement 5s, lifetime 10s → hard
DISARM+ERROR; a leaked >authority bake grinding at 2ms/s and logging loudly IS
the escalation signal).
STRUCTURE (MV-NORMATIVE): CorrState per (input-slot, audio-track) in
AudioState; R consumed only through the rsync_track_R() accessor (slot 0
hard-wired today); corr_us joins the sensor's inj term and every sink-label
measurement subtraction (anti-windup is structural — R feeds back only
realized trim, integration freezes while the slip probe reads ≠0).
DELIVERY-LIVENESS (§3): NEW per-rung g_mux_sent_wc wire-send watermark (one
relaxed store per successful av_interleaved_write_frame — the Newsmax2
dead-rung answer, owner-approved "build it") + DlvGate a_hi/v_hi watermarks +
mux_q depth; ALL rungs AND the input must be live across the whole dwell.
CONTAINMENT: DEFAULT ON (owner-directed 2026-07-17: every channel runs it
unmodified — parked and byte-inert when healthy, "it should work if channel
needs it or not"); kill PTV_NO_RSYNC_CORR=1 (kept forever); sensor off implies
corrector off.
Auto-disarm on sensor stale (incl. a master-side stale-track watchdog for the
one disarm the blocked audio thread cannot log), delivery death, event storm
(≥3 counted dwell resets/10min → 10min holdoff), implausible R (>5s sustained
5s), parked slip ≠0 >60s engaged, authority caps. One [PTV-RSCORR] line per
state change; stats field corr=±Nms (absent on a quiet channel).
GATES (fixture, this session): F1 +300ms-class bake converges (oracle-
confirmed on the wire, zero clicks on a real quiet-passage fixture,
pts-spacing flat); F2 mirror sign; F3 byte-inert armed-parked (healthy
content: audio ES byte-identical corrector on/off; per-track isolation —
clean sibling track untouched at byte level); F4 kill-switch parity (full ES
identity incl. video on the event fixture); F5 dwell immunity (STOP/CONT +
rewind seam + loudnorm); F6 delivery-death disarm/re-arm; F7 authority
disarm; F8 event-storm disarm; F9 WUCR/cadence/gate-skew non-coupling.
Independently reproduced + extended by the adversarial review (13 cells,
MERGE-READY): direction flip, pad-then-erase pair, 4.6s butt-jointed gap
(chase CORRECT — oracle +33ms tail), 9s event train byte-identical, 905s
clean channel silent under load. Numbers in the pre14 session notes.

(7k) CATCH-UP GOVERNOR FAILS OPEN ON AN UNTRUSTED RATE MEASUREMENT —
the Newsmax2 live defect (pre13; ptvencoder.c decode_thread governor +
ptvencoder_demux.c vin publish stamp + DIAG t= line).
WHY (live-proven, Newsmax2/cor-3 2026-07-16): pre11 restart-looped 4
births 01:50→04:07; every run wedged within seconds — dec=6.6/s on a
wire measured CLEAN (5.4Mb/s CBR 59.94pps, demux vpkt 60/s smooth all
run, vdrop/vcorrupt 0 at onset), vq pinned 725-784, dup 45/s, QSHED
churn + SELFHEAL every 5min re-stamping g_shed_wall so the governor
never released. Kill-switch A/B decisive: PTV_NO_CATCHGOV=1 added to
the channel env 04:20:13, the 04:21:11 restart of the SAME pre11
binary was instantly clean (dec 60/s, dup=0, vq=0). The realized brake
was ~160ms/frame ≈ 800000/gpps with gpps≈5 — a wrong-but-nonzero
measurement outvoting the declared 60 (the rr10 re-review A-1
residual, materialized), and NOTHING in the logs could show it: the
DIAG line carried no gpps.
FIX (three prongs, all fail-open):
 (a) TRUST GATE: govern only when measured >= declared AND the publish
     is FRESH (<30s, new vin_pps_wall stamp). Measured below declared
     is a broken measurement, not a slow source — declared itself can
     under-state the wire (29.97-with-fields on 59.94 = a 37.5pps
     brake), so an FFMAX floor is NOT sufficient: below declared means
     DO NOT GOVERN. An ungoverned catch-up burst is transient and
     recoverable; a brake that under-paces the wire pins vq full and
     self-sustains (shed → engage → starve → shed) until a human pulls
     the kill switch. Warm-up (measured==0) now also fails open — the
     birth backlog burst is exactly the recoverable kind.
 (b) ACTUATOR SELF-CHECK: each governor sleep is measured; waking
     >50ms late 3x in a rolling 10s (throttled/quantized wakeups =
     brake stretched by an unbounded factor) fails open for 60s with
     one [PTV-CATCHGOV] WARNING.
 (c) OBSERVABILITY (the N5 gap): DIAG t= line now prints
     gpps=measured/declared gov=engagement (+ govslip= strike count
     when >0) — `dec ≪ gpps*1.25 with vq pinned and gov=1` is now a
     log-diagnosable signature. PTV_VINDBG=1 traces the measurement
     window (RESET/PUBLISH) and governor transitions for field debug.
GATES: N1 3-phase fixture (declared=60 probe → genuine 8pps phase
publishes 8 → 60pps duty-cycled so >1s gaps freeze the window + churn):
pre12 reproduces the live signature (dec ~10/s vs 60pps wire, vq
pinned, no recovery), pre13 fails open and recovers to input rate ±2%;
N2 pre10 churn cell still binds (governance intact where measurement
is healthy); N3 rr10b-da/mv fixtures unchanged; N4 byte gate vs pre12
quiet-channel.
ALSO (7k, logging): [PTV-AVSYNC] DIAG estimate renamed lipsync= →
avlag= (avlag>0 = audio LATE) and [PTV-RSYNC] already prints R= — the
lipsync= token now appears ONLY on the -stats progress line (pre11
sensor, + = audio EARLY); the opposite-sign collision caused an
oracle-analysis error 2026-07-16.

(7j) SYMMETRIC DELIVERY GATE — hold EARLY VIDEO on the audio delivered
high-water (pre12; ptvencoder_gate.c §7.5b + encode_push_inner hook).
WHY (owner-demonstrated LIVE, AWE_Plus on cor-3, 2026-07-16): ffprobe of
the output read video start 1134.03 vs audio start 1131.69 — the mux
emits audio content ~2.3s OLDER than the concurrently-emitted video.
Cause: the fleet-wide loudnorm -af holds ~3s of audio inside its
analysis buffer, so audio content exits the pipeline seconds after the
same-PTS video already left. Players are fine (PTS-aligned) but the
WIRE is skewed: sync_check-class monitors (video_last − audio_last)
trip, and downstream buffers must cover the gap. The v0.7.0 gate is
one-directional — it holds audio that is EARLY; late audio has nothing
held for it, video simply leaves first.
FIX: per rung, a video packet whose DTS leads a_dlv_dts_hi (the newest
audio/copy DTS actually DELIVERED to that rung's mux_q — advanced by
the §7.5a drain/flush send loops; copied AC-3/MP2 counts, sparse
subs/SCTE-35 bypass as today) by more than 300ms (PTV_VDLV_BAND_US) is
queued FIFO until audio catches up. MEASURED, not assumed: on a channel
whose audio is not wall-late the audio waits in the §7.5a gate AHEAD of
the video front, so a_hi tracks the front within a tick and video is
never held — zero cost, byte-identical (fixture-proven). DEADLOCK
INVARIANT (comment in ptvencoder_gate.c): audio releases on
v_enc_dts_hi published at ENCODE time BEFORE the video packet can be
held; video releases on audio DELIVERY; the video hold never blocks its
thread (vmaxq overflow force-releases the OLDEST) — the cycle cannot
close; if the shape ever changes, the audio gate yields.
AUDIO-DEATH SAFETY (make-or-break, fixture-proven): if no audio is
delivered for PTV_VDELIVERY_CAP_MS (6s ≈ 2× the loudnorm class) while
video is held, ALL held video flushes and the hold DISARMS (one
[PTV-VDLV] WARNING) — an audio outage degrades to the pre12-less wire,
never a frozen channel; re-arms (one INFO) when delivery advances
again. A per-packet age backstop (same 6s, counted vdlvforced=)
releases through a flowing-but-permanently-behind audio path
(JLTV-class label spread) so pre12 never chases an upstream label bug
with unbounded latency. Sizing: hold FIFO = cap × out-fps + margin
[512..2048] slots; RSS bound ≈ cap × rung bitrate (~2.9MB @3.8Mbps top
rung). Single-input live with gated audio only: multiview slots share
one gate per rung (the high-water would key to the least-delayed slot)
— disabled with a startup note (pre10 D2 pattern); no-audio channels
disabled (must not pay the escape timeout at birth). Stats: vdlvhold=
(+ vdlvforced= when >0) + legend; lipsync=/lineage untouched (the hold
changes delivery timing, not labels; fps=/watchdog count emitted-to-
gate, so a birth hold shows normal fps).
GATES (local, cinestar full-mux tsp replay + x264 rung): W1 loudnorm
chain wire skew v−a median +1229ms (pre11) → −40ms (pre12), lipsync=
−1ms both, dup=0, vdlvhold≈1.2s steady = the measured audio hold; W2
plain chain 22MB output BYTE-IDENTICAL pre11↔pre12 (deterministic-join
live UDP); W3 45s both-PIDs audio-death: escape fired once at +6s,
fps never left 24.9–25.0 (video never froze), disarmed window clean,
re-arm on resume — the post-resume +45s audio-early label spread is the
KNOWN pre-existing #33 audio-only butt-joint (pre11 control identical:
lipsync=+45s, wire +47s; pre12 clamps the wire to +41s = its 6s bound);
W5 rewind seam (−305s shared backward jump, TruBLU class): LAYERA
jump/flush/AGLUE lines line-for-line identical pre11↔pre12, lipsync=
−6ms identical, and the gate re-closed the post-seam wire (+2059ms →
−43ms); SCTE-35 fixture: demux/copy path identical pre11↔pre12 —
NOTE the audio-batch branch itself cannot mux SCTE-35 (v2 0002 is not
an ancestor here; stream lands as bin_data with no packets on BOTH
binaries — pre-existing branch gap, unchanged by pre12, restored when
0002 stacks on); W6 held ~150 pkts ≪ 512 maxq at the 6s bound, RSS
pre12 127.6MB vs pre11 128.3MB. KNOWN SEMANTICS (deliberate, spec'd): a
channel carrying a dense COPIED audio track anchors a_hi at the video
front (the copy is delivered in lockstep), so the wire always has
fresh audio beside video, but the -af-delayed TRANSCODED track still
trails by its hold on such channels — same as pre11 (w1b: AC-3 copy
+8ms, AAC +1.9s). PTV_NO_VDELIVERY=1 reverts.

(7i) RESAMPLER-SCOPED SLIP PROBE — buffering -af hold no longer biases
lipsync= (pre11; ptvencoder_audio.c sensor + build_audio_filter).
WHY (pre9 review Defect 1, shipped as known-limitation, FALSIFIED LIVE):
the review accepted the bias because no production channel ran a
buffering -af — then the owner re-enabled loudnorm FLEET-WIDE 2026-07-13
(chain `aresample=async=1000:min_hard_comp=0.03,loudnorm=...,
aresample=48000`) and genuine pre9 channels on cor-3 (Daystar, Mysteria,
Newsmax2) read lipsync=+2913..+2919ms — exactly the fixture bias
(+2914ms) — biasing the entire sensor soak.
ROOT CAUSE: the pre9 slip term spanned the WHOLE -af graph (door label
head `acomp_exp_us` − sink head − swr_get_delay), so any filter that
BUFFERS content (loudnorm's ~3s analysis window) parked its hold in
slip. But a passive filter's hold preserves labels — content comes out
carrying the labels it went in with, the content→label mapping m_a is
untouched — it is shared latency, not desync.
FIX: scope the label-head pair to the async-aresample FILTER's own
links: slip = (input-link label head) − (output-link label head) −
swr_get_delay, via FilterLink.current_pts_us + the link frame/sample
counters (libavfilter/filters.h, in-tree; all maintained by the generic
consume path on every frame crossing a link). current_pts_us is the
START of the last chunk CONSUMED off a link, so true heads are
reconstructed symmetrically: head = start + avg consumed-chunk duration
(sample_count_out/frame_count_out — exact for steady chunking: mp2
1152-sample frames in, loudnorm's 100ms consume quantum out), and the
output head additionally adds the QUEUED duration (sample_count_in −
sample_count_out: produced-but-unconsumed frames sitting in the link
fifo carry labels dense above the consumed head). Fixture-measured,
both reconstructions matter vs the 50ms dead band: consumed-start
labels alone left a false +26..+40ms residual through loudnorm (its
100ms quantum vs the 24ms input frames) — with reconstruction the full
production chain reads slip=+0, R=−1ms. The aresample AVFilterContext
is captured alongside fg_swr at graph build (and cleared/re-found
across AFMT rebuilds). Filters before OR after the resampler are now
outside the probe, whatever the chain order; the boundary still sees
exactly the parked-compensation class (labels diverging from target
while the swr backlog stays flat = [PTV-SWRDELAY]'s reason to exist).
50ms dead band unchanged.
SCOPE NOTE (for the record, unchanged semantics): a rate-CHANGING -af
(atempo) genuinely alters the content mapping; the sensor treats the
user's -af chain as label-faithful and never measured that class — pre9
read it as a bogus constant (its hold), pre11 reads 0. Out of scope by
design, same as source-label lies (TRACKUP): R = pipeline-ADDED desync.
GATES (dg-run/tsp harness, fresh build): L1 EXACT production loudnorm
chain on a clean channel ≥10min: lipsync settles ±40ms of 0 (was
+2914); L2 injected −300ms label shift THROUGH loudnorm: R reads the
injection ±40ms (the fix must not eat real desync); L3 aresample-only
rr9 core gates (a300b/v200b/b70) identical to pre9/pre10 ±5ms; L4
fx-wcl350 byte gate IDENTICAL (sensor stays passive); L5 stats/DIAG
format unchanged; L6 CPU unchanged. Legend caveat replaced by the
exclusion note; (7g)'s KNOWN LIMITATION is RESOLVED here.

(7h) BIRTH-ARMED CHURN — MODE RELEASE + CONSUMPTION RATE-SHAPE (pre10;
ptvencoder_clock.c detector / ptvencoder_gate.c CUSHION_RELEASE /
decode_thread governor / ptvencoder_demux.c degraded admission).
WHY (pre10 Phase-A verdicts, local 4-instance birth-contention cells,
p8deep = live depth): the live churner is a CAPACITY-DEFICIT LIMIT CYCLE
armed at birth — video_q fills to exactly the live cap 784, [PTV-QSHED]
full-cycles with median period 6.2s (live ~6s), frame_q starved 88-97% of
samples, dup 52/s at depth. Every armed state releases either never
(g_delivery_maxq, by design) or only on conditions the churn itself makes
unreachable: the cushion tier arms at birth (~6s under contention) and its
only release is 6h with ZERO starvation episodes — each cycle resets that
clock, so post-recovery residue held cushion=2535ms + fqhw=160 + grown
gate caps 12min after full recovery (in production: frame pool + NVENC
surface registrations pinned at maximum forever, WUCR railed −15000ppm
filling a target the deficit can never fill). And the post-shed catch-up
decode path is UNGOVERNED (frame_q pushes are drop-oldest NONBLOCK, so
backpressure vanishes exactly when it matters): measured catch-up dec p95
2.2x realtime (133/s on a 59.94 channel) — N co-located churners
burst-feed a shared device in phase (the owner's "feeding it with bursts"
observation). Provenance: rc enters the SAME stuck state at identical
aggregate cost but expresses it as per-packet mid-GOP shredding that at
live depth also kills audio at the demux door (adrop 29.4/s = ~58% of
audio packets, garbled slow-motion output) — the DO-NOT-REGRESS-TO
baseline; pre8's whole-GOP expression keeps adrop 0 and honest frames.
FOUR CHANGES (kill-switch each; ALL structurally inert on a healthy
channel — byte-gate proven):
(e) CUSHION RELEASE [PTV_NO_CUSHREL]: the pre8 (b)/(c) starvation
contradiction (frame_q <=2 while input FLOWS, g_v_arrive_wc) applied to
the adaptive TIER — holding a deeper fill target for a buffer the deficit
can never fill. Held >=60s with the tier raised ->
cushion_escalate(CUSHION_RELEASE): tier back to base + symmetric gate-cap
restore (same stores as SHRINK), loud [PTV-CUSHREL], one release per
firing with a 60s re-fire floor + 10min post-release GROW suppression (a
persistent deficit would otherwise re-GROW seconds later and flap the
pair once a minute). The timer forgives <=5s refill blips — the ~6s cycle
refills frame_q ~1-2s per cycle, so demanding 60s CONTINUOUS starvation
would be unreachable under exactly the symptom (starve fraction measured
0.88-0.97). Input NOT flowing hard-resets the timer: a genuine
stall/outage KEEPS its cushion (STOP/CONT gate).
(f) GOVERNED CATCH-UP [PTV_NO_CATCHGOV]: deficit-recovery decode capped
at 1.25x THE INPUT's realtime — per-frame floor 4/5 of the INPUT tick,
each decode thread (mv slot or single) pacing by ITS OWN input's rate:
the demux-measured arrival pps (4s gap-guarded window, published per
input), clamped to the declared header rate while the measurement warms
up; with NEITHER available (VFR at startup) the governor FAILS OPEN — an
ungoverned burst is transient, a governed wedge is permanent. [rr10
review fix D1: the first cut paced by the MASTER OUTPUT tick — any input
whose pps exceeds 1.25x out-fps (mixed-fps mv slots, single inputs
decimated by -r) was governed below its own arrival rate, vq re-capped,
QSHED re-stamped g_shed_wall, and the governor manufactured a PERMANENT
shed cycle (fixture: 65 sheds still firing at t=300 + WUCR railed
-14400ppm vs pre9's 14 ceased at t=134).] Engaged ONLY while a
self-shed/heal happened within 10min (g_shed_wall, never stamped on a
clean channel) AND video_q holds >1s of INPUT backlog; disengage is
by BACKLOG DRAIN, not the time window, so the window cannot expire
mid-backlog into an ungoverned tail burst. Under contention the floor
never binds (decode is slower than it); normal steady-state decode runs
1.0x by supply and never sees a sleep. Max sleep per frame = 0.8 of the
input tick at any fps (13ms at 59.94, 32ms at 25) at packet boundaries
keeps the pre8 heal executor reachable (rr8 defect-1 history).
The shed itself stays — correct load-shedding; only its aftermath stops
arriving as a device-max burst.
(g) PHASE JITTER [PTV_NO_PHASEJIT]: deterministic per-PID +/-20%
(g_jit_milli 800..1200, Knuth hash of getpid()) on the head-shed
depth-gate margin (128 -> 102..153 pkts) and the SELFHEAL 5min re-fire
(4-6min) — co-located instances cannot phase-lock their burst cycles.
Thresholds are consulted only inside shed/heal paths: inert when nothing
sheds.
(h) DEGRADED MODE [opt-in PTV_DEGRADED=1, DEFAULT OFF]: >=3min of
persistent QSHED full-cycles (train = tail-arms <=30s apart; median cycle
6.2s) -> flush the stale backlog (selfheal re-prime) and go DEMAND-DRIVEN
at the live edge: an arriving GOP is admitted only when video_q <= ~1s —
the queue depth IS the decode-throughput measurement (no estimator), all
decisions at IDR boundaries only (admission never flips mid-GOP), and
retained latency self-scales with the deficit (~2s content/utilization)
instead of accumulating. DESIGN ITERATION (fixture-measured, two rounds):
modulus-K admission stopped the full-cycles but thereby stopped their
latency-SHEDDING — vq parked at 8s of content = 60s of DECODE TIME on a
12% box, hs grew +59s monotonic, and audio (A/V-locked to that delay)
died at the demux door at ~40/s (the rc class); the defaults churn keeps
hs bounded 8-14s by head-shedding old content and audio demonstrably
rides that. Demand admission reproduces the churn's live-edge property
without its cycle. 60s of CONTINUOUS decode headroom (frame_q un-starved
with vq shallow) releases back to full admission at that IDR (re-entry
needs a fresh 3min train — hysteresis). Loud [PTV-DEGRADED] enter/status/
release. Default-off because the local repro cannot prove the production
self-sustainment it targets (state-dependent NVENC/RM/VRAM per-frame
cost) — it ships as the cor-3 experiment lever; byte-identical no-op with
the env unset.
DEGRADED SCOPE + KNOWN LIMITS (rr10 review round): SINGLE-INPUT ONLY
[rr10 D2] — on multiview the entry's backlog flush (g_selfheal_req) has
no decode-side consumer (mv slot decode runs with d->hold) and the
release headroom reads the COMPOSITE frame_q, the wrong signal for a
slot; PTV_DEGRADED=1 on a multiview invocation is hard-disabled with a
loud [PTV-DEGRADED] startup WARNING. With PTV_NO_SELFHEAL set, the entry
backlog flush is SKIPPED [rr10 advisory 4] — degraded admission then
converges to the live edge only as demand admission drains the stale
backlog (slower, no wedge). Entry is CALIBRATED TO ~6s GOP-shed cycles
[rr10 advisory 1]: full-cycles more than 30s apart never form a train,
so very-long-GOP channels (e.g. 24s-GOP mpeg2: cycles every 50-67s)
never enter — the lever is a silent no-op there (scaling the train gap
with GOP length is a possible later behavior change, not taken). Known
pre-existing (not pre10): a mid-stream UDP join on long-GOP mpeg2 can
take ~24s to the first sequence header at graph build (probe behavior).
GATES (pre10-cell.sh/pre10-sum.py fixtures + dg-run byte gate; numbers in
the session report): G1 p8deep-equivalent churn cell — dup <=52/s, catch-up
dec p95 <=1.3x realtime (was 2.2x), adrop 0, no sustained ~6s full-cycle
train under contention beyond isolated sheds; G2 post-lift recovery <2min
unchanged (dec settles 59.94, dup slope 0, vq drains); G3 release
correctness — [PTV-CUSHREL] fires under a sustained contradiction
(PTV_SLOW_DEC_US cell) and does NOT fire across a 90s sender STOP/CONT
(cushion retained through a genuine stall); G4 clean-channel byte gate —
fx-wcl350 pre9-vs-pre10 output BYTE-IDENTICAL (all four features
structurally inert without a shed/starvation episode); G5 churn-cell
demux adrop stays 0 (the rc 29/s door-kill class must never return).
rr10 FIX-ROUND RE-VALIDATION (input-rate currency + mv DEGRADED gate):
R1 rr10b-da cell (59.94p in, -r 30000/1001 out, 60s slow-decode window)
— fixed: 7 full-cycles all in-window, tail ZERO sheds, head-shed 987
pkts, dup frozen 257, no WUCR rail (rejected build: 65 sheds churning at
t=300, railed -14400ppm; pre9: 14 ceased t=134); attribution leg
PTV_NO_CATCHGOV=1 statistically identical (6/942/253). R2 production-
mirror 4-input mosaic, slot0=59.94p: 21 full-cycles / head-shed 1305 vs
pre9 26/1327 (rejected: 51/6233 churning). R3 churn cell reproduced (dup
52.1-52.3, catch-up decP95 75-76, adrop 0, CUSHREL at 60.0s x4). R4 byte
gate IDENTICAL (62652416 B). R5 90s STOP/CONT zero CUSHREL, cushion
retained. R6 degraded single-input lifecycle intact + 2-input mv with
PTV_DEGRADED=1 log-proven disabled at startup.

(7g) RESIDUAL LIP-SYNC SENSOR, PASSIVE (pre9; component 1 of the
residual-sync supervisor — analysis/ptvencoder-residual-sync-supervisor.md).
WHY: every desync class so far needed its own detector+glue, and one missed
event bakes a permanent offset the internals cannot see (blind-sensor
history: house-stamped-audio vs house-stamped-video cancels by
construction; [PTV-LIPSYNC]'s async_pad accounting read −2986ms on a
channel the oracle measured +24ms, Lindel 2026-07-15 — resampler ACTIVITY
is not desync). This round ships the NON-BLIND sensor only — NO ACTUATION
(grep-proven: every g_rsx read terminates in av_log/snprintf); the
corrector is a later round, gated on this sensor matching the external
oracle in a live soak.
DESIGN (full model at the RsyncSense declaration in ptvencoder.h): each
stream's source→output content mapping measured independently against the
post-demux (post-glue) label domain + a per-stream ledger of every label
EDIT the pipeline itself made:
  m_v = EMA[out−src] per EMITTED frame (dups included — the dup ratchet is
        a real presentation shift, MEASURED, not read back from house_skew,
        a control variable); out on the exact-rational axis (the integer
        tick would re-import the ~10ppm NTSC drift into the sensor);
  m_a = EMA[out − (sink_src − inj) − slip]: inj = AGLUE glue_off + AVLOCK
        house_skew (recovers the RAW post-demux label at the sink); slip =
        the resampler's UN-REALIZED correction (door-label head − sink-
        label head − swr_get_delay, 50ms dead band) — the parked-slip
        class that label math alone is blind to ([PTV-SWRDELAY]'s reason);
  E_s = per-stream demux label-edit ledger (discontinuity self-rebase,
        LAYERA flush persists, pre5 retro-corrections; pure 2^33 wraps
        EXCLUDED — always genuine+shared, and posting them would spike R
        by the wrap period during every A-before-V wrap straddle);
  R = (m_v+E_v) − (m_a+E_a), + = audio EARLY (= −(disc-oracle "ADDED",
      which prints + = audio made later)).
Shared source discontinuities and AVLOCK-realized retiming cancel (a glue
that moves BOTH ledgers equally is latency, not desync — the wedge/
AUTO-BANK posture); what shows: AGLUE relabel-erases (glue_off),
per-stream-UNEQUAL demux rebases (the JLTV/Azorse wrong-glue bake class),
parked resampler slip, and any label-followed single-stream jump.
Aresample pads/drops that fill genuine label gaps are mapping-neutral by
construction (label-referenced accounting, not span accounting).
SURFACE: `lipsync=±Nms` on the stats line (a0:/a1: per track when
multi-track; `--` when a side has not flowed for 3s — no stale anchors) +
rate-limited [PTV-RSYNC] DIAG line (R + dm/ev/ea/glue/hs/slip components)
under PTV_DIAG. Single-input only: multiview publishes NOTHING (n_a=0, mv
stats line unchanged) rather than garbage — per-slot lineage belongs to
the compositor, a later round. PTV_RSYNC_SENSE=0 disables.
GATES (local dg-run/tsp harness; oracle = disc-oracle differential
POST−PRE, instrument-constant-corrected; agreement bands ±20ms clean /
±40ms events; detailed numbers in the session report):
  (1) clean fx-smoke steady state: R vs oracle within ±20ms (including the
      sample's own −13.98s LAYERA glue: ev=ea=−13980ms cancel exactly);
  (2) baked offset: audio −300ms label shift (backward absorber erases →
      E_a=+300ms) — R = −300ms-class, agrees with the oracle incl. sign;
      +300ms forward control (AGLUE GAP-pads, faithful): both ~0;
  (3) event neutrality fx-wclose / fx-splitband: R back within ±40ms after
      the glue, no spurious drift during LAYERA buffering;
  (4) wedge (PTV_SLOW_DEC_US window): R bounded and near 0 post recovery —
      hs-injected pads are matched by the measured video ratchet;
  (5) fx-wcl350 full-file BYTE gate pre8-vs-pre9 IDENTICAL (passive proof)
      + battery spots line-identical modulo the new fields; 15-min soak
      lipsync= flat near 0, CPU unchanged;
  (6) sign proof: video −200ms label shift (absorber erases → E_v=+200ms →
      video presented later) reads lipsync POSITIVE (+ = audio early).
      (The forward +200ms variant is NOT a sign fixture: it passes the 1s
      forward threshold unabsorbed = faithfully realized = added 0.)
LIVE SOAK MUST VALIDATE before the corrector round (the design doc's hard
gate): sensor-vs-oracle SIGN and SLOPE agreement on (a) a clean channel,
(b) a TruBLU rewind session, (c) a provoked escape/garbage episode. A
sensor that disagrees with the oracle is discarded, not tuned around.
KNOWN LIMITATION — RESOLVED in pre11 (7i) (adversarial review Defect 1,
fixture-proven, then falsified live by the 2026-07-13 fleet-wide loudnorm
re-enable: Daystar/Mysteria/Newsmax2 read +2913..+2919ms): the pre9 slip
probe (audio.c drain) measured door-label head − sink head − swr_delay =
the WHOLE -af graph's hold, so a buffering filter (loudnorm: +2914ms
constant false audio-early; long lookaheads) biased R by its hold
forever. pre11 scopes the probe to the async-aresample filter boundary —
see (7i). Soak interpretation notes from review: (a) AWE-class sources whose
labels lie read R=0 BY DESIGN (R = pipeline-ADDED desync only — the
pts-spacing flatness gate stays mandatory, TRACKUP class invisible here);
(b) EMA τ30s → alert only on multi-minute dwell; (c) parked slip <50ms is
under the dead band (floor).

(7f) #32 WEDGE — GOP-COHERENT VIDEO OVERFLOW + STARVATION-CONTRADICTION
RECOVERY (pre8; demux_dispatch/decode_thread/output_thread/cushion_escalate).
THE DEFECT (live-proven on cor-3 2026-07-15, owner-tcpdump-verified clean
wire; the most severe known): slow NVDEC init (mass-restart GPU contention)
→ video_q fills to cap (observed vq=664 pinned) → the demux TAIL-DROPPED
arriving video PER-PACKET, MID-GOP (~70% dropped) → the decoder received GOP
fragments and produced ~11% of realtime (5.6 pkt/s on a 50fps channel) → the
queue never drained → the drop policy fragmented its own input FOREVER on a
continuous wire. Self-sustaining; entry also mid-run whenever the consumer
fell behind long enough (Newsmax2, 20min after a clean single restart).
Escape only on a load lull, and even then the AUTO-BANK/delivery ratchet
kept the channel up to ~92s behind live permanently (Daystar_esp). Version-
independent — the tail-drop policy is ancient. Wedge signature: frameq=1
pinned + vq at cap + rho railed −15000 + dlvhold ratcheted + vdrop climbing
+ tick-multiple ASTEP flood, all with clean input.
LOCAL RULE-0 FIXTURE (new stress knob PTV_SLOW_DEC_US windowed per-packet
decode cost — the faithful slow-NVDEC stand-in; PTV_SLOW_US slows the OUTPUT
thread, which frame_q drop-oldest decouples from video_q): ntsc60 59.94fps
g60 looping UDP, 40ms/pkt (32% consumption) for t=60..150s. PRE7 reproduced
the full signature: vq pinned 782-784(cap), frameq 0-1 for one continuous
87.3s starvation, vdrop 2893 climbing per-packet mid-GOP, dup ~40/s,
rho −15000 railed, async +489k ppm, dlvhold 3.3→22.2s ratchet, hs +35.8s
monotonic, 1463 ASTEP + 1047 ACOMP, ~556 in-window h264 fragment-decode
errors; recovery only by a 48s content leap.
FOUR FIXES (each with a kill-switch):
(a) GOP-COHERENT OVERFLOW [PTV_NO_QSHED]: when video_q must shed, never
drop random tail packets. Demux overflow → requests a HEAD flush from the
decoder (only the consumer can pop the head): decode drops whole oldest
GOPs — head to the next keyframe, which then decodes — one GOP per request,
depth-gated against stale requests; meanwhile the demux TAIL-drops the
arriving stream to the next IDR that fits, so the queue never holds a
headless GOP. The decoder ALWAYS receives contiguous decodable GOPs → runs
at full speed the instant it can consume → the fragmentation feedback loop
is structurally impossible. Head-shed also drops OLDEST content first =
overflow now DRAINS latency instead of pinning the stale head. Audio
overflow sheds whole frames oldest-first (was drop-newest). All sheds are
accounted: "[PTV-QSHED] video_q overflow: dropped GOP <n> pkts (<ms>ms)"
(rate-limited, honest totals).
(b) RATCHET RELEASE ON STARVATION [PTV_NO_RATCHREL]: frame_q ≤2 frames for
≥5s while input IS flowing (new g_v_arrive_wc demux stamp) with an ARMED
bank = holding gate latency for a buffer that is empty — a contradiction
(the wedge/aftermath shape). cushion_escalate(BANK_RELEASE): bank + gate
caps back to base immediately instead of the 6h decay; blocking push
disarms, retained latency drains via the normal catch-up path. Normal
deep-bank operation is untouched (a delivery gap = input NOT flowing; a
catch-up refill = frame_q NOT starved).
(c) SELF-HEAL RE-PRIME BACKSTOP [PTV_NO_SELFHEAL]: the same contradiction
sustained ≥30s → the decode thread flushes video_q + its own state
(avcodec_flush_buffers) and resumes at the next IDR — what a supervisor
restart achieves, in-process, anchors preserved. Rate-limited 1/5min,
loudly logged [PTV-SELFHEAL].
(d) SELF-MADE-GAP LOG HONESTY: every self-inflicted drop stamps
g_shed_wall/g_shed_cnt; AGLUE/ASTEP lines within 5s of one carry
" [self: N pkts shed]" so our own drops are never again misread as source
burstiness (the "bursty channel" taxonomy was self-portraiture — owner
mandate). Log shapes byte-identical when nothing was shed.
GATES (pre7 = 77e7410e61 + knob vs pre8, same fixture): in-window h264
fragment errors 556→2 (only the identical 154-line tune-in burst remains);
decoder input whole GOPs (QSHED head 1765 pkts + tail 384, fully accounted
vs blind vdrop=2893); hs bounded sawtooth ≤13.4s vs +35.8s monotonic;
dlvhold ≤14.9s sawtooth vs 22.2s pinned; ASTEP 655 vs 1463; adrop 0 vs 361.
RECOVERY after release: dup slope→0 and frame_q refilled 157/160 by +7s,
dlvhold 14.9→2.99s by +17s (→ baseline ~1.9s), retained latency +1.63s
(cushion-scale) vs pre7's 48s content leap — full recovery ≤60s: PASS.
BIRTH cell (bo birth, frozen 20s at spawn, 25fps): pre8 comes up clean with
BOUNDED retained latency — one accounted head-GOP shed at CONT (61 pkts/
1200ms), dlvhold 3.6→2.4s (baseline) by +5min vs pre7 5.2-5.9s still
draining (~10min more to go). DBL cell (STOP 20/5/10 — the AUTO-BANK
ratchet): pre7/pre8 SHAPE-IDENTICAL by design (bank 12s, dlvhold ~10.5s
pinned, buffers FULL = no contradiction, (b) correctly silent) — normal
deep-bank operation untouched. (b) cell (dbl-armed bank + slow-consumer
window): pre8 "[PTV-CUSHION] BANK released (was 12.0s): frame_q starved
5.0s with input flowing" at exactly 5.0s, caps back to 3.0s, dlvhold then
DRAINS 10.5→5.5s and falling; pre7 REBUILDS the ratchet after the window
(bank climbing back toward 12s, dlvhold rising — 6h decay the only out).
(c)-alone cell (PTV_NO_QSHED+PTV_NO_RATCHREL, the slowdown fixture): the
wedge re-forms exactly as pre7 (vdrop 2000, 495 fragment errors, hs to
+34.3s); [PTV-SELFHEAL] fires at 30s, flushes 783 pkts + decoder, resumes
at IDR — hs collapses +12.0→+1.25s at the heal; full recovery post-window
(dlvhold 22→2.9s). Rate limit 1/5min held. The heal is what a supervisor
restart achieves, in-process. (Session-109 rule applied: the post-heal
drop-until-IDR carries a 5s escape so long-GOP sources can never freeze.)
REGRESSION BATTERY (14 fixtures vs the pre7 baselines, dg-run live-UDP +
tsp regulate): wclose/sym/aonly/b300/tb900 (tb900 vs the valid rr7-p7
baseline — the dg-tb900-p7 file was a truncated pre-event run) event-line
IDENTICAL; splitband/mir2/dbl/tb30/wcl400/wc520/att-u900/att-b80 identical
applied offsets, verdicts, vid_err values and line shapes with only
buffer-cycle count jitter (flush pkts ±1-6; the mir2 GAP hole +456→+552ms
= exactly 4 extra OLD mp2 frames × 24ms) — same class and magnitude as the
pre7 A/A control (p7 vs rr7-p7: 64→70, +456→+576). fx-wcl350 full-file
byte gate: fresh QUIET-BOX serial pre7-vs-pre8 A/B FULL-FILE BYTE-IDENTICAL (62,652,416 bytes; a first contended-box attempt was root-caused to the pre7 leg running concurrent with the soak — fps=1.7 stall, invalid A/B).
20-min clean soak: dup=0, hs=+0, rho ppm-scale, zero QSHED/SELFHEAL/BANK
events (3 identical +824ms source-label AGLUE GAPs = a known sample
artifact, present on pre7 too; post-EOF starvation tail = input-ended
artifact). NOTHING regressed — the new machinery is inert without
overflow/starvation, and log shapes are byte-identical when nothing shed.
FOLLOW-UP note: retained-latency drain after a release rides the normal
catch-up path (ppm-scale + drop-oldest), minutes not seconds — deliberate
(no viewer-visible fast-forward).
FOLLOW-UP (out of scope this round, noted): the WUCR ±15000ppm sustained
slow-down authority cap is structurally too small vs a consumer running
≥5% slow (rails during any wedge); revisit with its own fixture.
REVIEW DEFECT 1 (rr8 adversarial review, fixture-proven; FIXED in the
follow-up commit): the new vq_tail_drop mode exited ONLY on a KEY packet
that fit — on a no-IDR source (intra-refresh / encoder-restart feeds, or
any GOP longer than the ~13s queue) no IDR ever came: the demux never
resumed sending, the decode thread blocked forever on the emptied video_q,
and the [PTV-SELFHEAL] request was NEVER SERVED (the heal executor lives in
that blocked thread) → permanent freeze-frame with live audio (noidr2
fixture: pre8 dec frozen 214s, dup climbing 60/s; pre7 fully recovered).
The Session-109 rule was in DUKF and the heal resume but not here. FIX:
(1) vq_tail_drop carries the same g_dukf_escape_us time escape — no IDR
within 5s of arming → resume sending non-IDR ("[PTV-QSHED] tail escape",
deadline re-armed if the queue is genuinely full again, so freeze episodes
are bounded by the escape, never a full GOP); (2) decode_thread recv is now
a timed poll that serves a pending g_selfheal_req on the empty-queue path,
so the heal stays reachable even when no packet ever arrives; (3) the
heal's avcodec_flush_buffers is DEFERRED from request time to IDR-arrival
(fixture-forced: flushing at request time destroyed h264 sync, and with no
recovery point in the stream the decoder then consumed packets forever
without emitting a frame — a permanent freeze the heal itself caused; the
mid-GOP escape now resumes with the decoder deliberately unflushed, its
established sync being the only one a no-IDR source will ever have.
Observably identical on IDR-rich sources — no packet touches the decoder
between request and IDR).

(7e) LAYERA CONTINUING-STREAM KEEP — cycle-2 video deletion on split events +
borrowed-base false crossing (pre7; ptv_disc_flush + demux loop). On every
split (two-cycle) discontinuity event, the second cycle's buffer holds ~500ms
of packets from the OTHER, already-glued stream; ptv_disc_classify's
borrowed-base fallback matched them against the jumping stream's bases, they
landed OLD, and the flush DELETED them — measured (PTV_DISCDBG localization,
fx-wcl400/fx-wc520 live-UDP): flush-2 discarded 25/31 CONTINUING VIDEO packets
(0.5-0.6s), and because the deletion breaks the decoder reference chain the
on-air picture loss ran to the next IDR — content-coverage instrument: 65 ref
frames (2.6s) of post-seam content missing on wcl400, 52 (2.08s) on wc520 —
a visible skip per split event (live: Azorse 2026-07-14 05:57 flush "160
pkts: old=22 new=138", the 22 = continuing video). A/V sync was unharmed
(house dup-fill + AVLOCK compensate) — picture continuity was the defect.
FIX (a): at flush, an own-continuous packet (|delta vs own last_dts_us| <=
1s at arrival, tracked per packet) of a stream with NO own bases this cycle
is never classified against borrowed bases. It is KEPT ON ITS OWN TIMELINE
AT OFFSET 0 (timeline 2 — exactly what the normal path would have dispatched)
when the stream is already on the event's continuous timeline (video:
pair_vid_defined; audio: pair_has/pair_prov) AND the cycle's trigger is a
transcoded dense stream (vstream/astream); otherwise it keeps the legacy
discard shape (timeline 0 — where legacy classification put it in every
pinned fixture). Kept-continuing packets advance last_sent_dts without the
applied offset; a separate "[PTV-LAYERA] flush kept N continuing pkt(s)"
line reports them (the main flush-line format is pinned). Both narrowing
gates are deliberate: no-pair-state streams keep the first-cycle video-only
discard byte-identically (fx-att-u900/b80, the GAP-pad shape), and
copy/unconsumed-triggered cycles (TruBLU rewinds: the AC-3 leg crossing
~0.6s after video+audio already glued, fx-tb30 flush-2 old=47) keep
production-proven behavior byte-identically per the TruBLU mandate —
INCLUDING their continuing-stream discard, a known, deliberately retained
cost this round.
FIX (b), same mechanism (pre6 review residual 4): the demux-loop transition
record (classify==1 -> record own bases + transitioned) is gated on
!own_cont — a NON-jumping stream whose labels coincidentally land within the
100ms tolerance of the partner's new base no longer "crosses" with fake own
bases and off≈0, which had routed the full partner offset as an expected
step (fx-att-rpt event 2 — a mirror pair: video +3.020 with a REAL mp2 jump
−2.856 arriving ~380ms later; pre6's fake early all-transitioned flush is
gone, the cycle runs to timeout and the audio's real jump joins it → pre7 =
one both-crossed flush, applied −2.980, expect −5.548 registered and
APPLIED; landmarks within 20ms of pre6, oracle within 1 bin — the fake
crossing removed, the real one handled; adversarial-review-corrected
description). A genuine crosser's first stepped packet has own_cont=0
(>1s own delta, dts-based), so every real transition records exactly as
before. SCOPE (review-corrected): the keep applies to ANY transcoded-
triggered cycle inside the 5s pair window — including independent wobbles
while another PID holds the window open (fx-dbl 3c wobble: old 39->12,
kept 26) — not only strict two-cycle splits; verified strictly better at
pre6 oracle values everywhere. Both fixes only under g_shared_flush
(PTV_NO_SHARED_FLUSH reverts wholesale).
Gates (pre6 = 3973c97cab vs pre7, live-UDP dg-run + tsp regulate):
fx-wcl400/fx-wc520 — flush-2 "old=43 new=24" -> "old=18/12 new=24" + "kept
25/31 continuing", applied offsets, +596/+452ms expect registration and
AGLUE APPLIED lines byte-same as pre6; content coverage across the seam 65
missing ref frames -> 0 (wcl400; review re-measured 57->0), 52 -> 40
(wc520; the 40 = the source's own mid-GOP label-jump decode loss —
review-verified a STRICT PREFIX of pre6's hole, no video deleted by pre7);
oracle differential 0ms both (pre6 values). fx-att-rpt event 2 as above.
Byte gates (pre6-vs-pre7): fx-wcl350 full-file BYTE-IDENTICAL; fx-tb30/
fx-att-u900/fx-att-b80 gate on log-line/flush-shape equality (their A/A
controls byte-differ per run — live house-clock anchoring; the pre6-review-
established criterion). Regression battery
wclose/splitband/mir2/dbl/sym/tb900/aonly/b300 at pre6 oracle numbers and
line shapes (split-event flush lines gain the kept-continuing line and
smaller old= counts — documented per fixture in the session notes).
20.4-min clean-source soak: zero events, stats flat.

(7d) SHARED-FLUSH 3a INHERITS IN EVERY BAND — split-flush in-band bake
(pre6; ptv_disc_flush). Live (Azorse_TV 2026-07-14 05:57): video-only flush
applied −6.857; the audio-only flush 3s later applied its OWN −6.961 because
the 104ms disagreement sat inside PTV_PAIR_EPS_US (3a band kept aud_off) —
the split baked 104ms of relative A/V desync per event. In a SAME-cycle full
flush a sub-band disagreement is bookkeeping (ONE offset either way,
alignment preserved); in a SPLIT flush the audio-only cycle applies a SECOND
offset, permanently erasing the trailing-OLD discard hole + the sub-band
A-vs-V jump difference. FIX = 3a inherits pair_vid_off_us in EVERY band when
a crossing stream has not yet applied the event's offset; the sub-band
mismatch is REGISTERED for the content path (ptv_pair_expect) down to the
AGLUE engagement floor (g_aglue_ms — below it the glue never examines the
step and aresample=async soft-converges it unregistered; a registered
micro-step could mis-consume an unrelated later step within the TTL).
Same-cycle 2b band path untouched — both-crossed single-flush in-band
behavior stays byte-identical (the TruBLU mandate); 3b/3c/2d unchanged.
Gates (A/B pre-fix vs pre6, live-UDP dg-run + silencedetect landmark +
xcorr oracle): fx-splitband (V+6.02@115 / A+6.22@117.5, offsets differ
220ms in-band, cycles 2.4s apart) — pre5 baked −200ms (landmark: the
source's +200ms audio-later shift erased), pre6 +20ms (inherit −6.000,
+220ms registered, AGLUE "matches the shared-flush expected step —
APPLIED", landmark shows audio +220ms); fx-wc520 (interleave-lag split,
452ms in-band) — pre5 −440ms added, pre6 +40ms; tb900/tb30 TruBLU split
rewinds — vid/aud offsets agree exactly, applied values and log lines
identical pre-fix vs pre6; fx-sym flush 1 (same-cycle band) byte-identical,
flush 2 (split leg, copy-only AC-3) now carries the event offset −15.144;
regression battery mir2/dbl/sym/tb900/tb30/aonly/b300 all at pre5 oracle
numbers; 20.5-min clean-source soak zero flushes, stats flat.

(7c) LAYERA PARTNER-CROSSING DETECT — the escaped-step defect (pre6; demux
loop). Live evidence (cor-3, 2026-07-14): JLTV — video +6.033s jump detected,
video-only partial flush (applied −6.000); the partner AUDIO step (+6.5s)
arriving at the window close NEVER produced a jump line — it escaped the
discontinuity layer entirely, fell through AGLUE's >1000ms cap ("left to the
discontinuity layer", which never took it) and hit aresample as a raw ~8s
input-pts hard pad; measured output video−audio label spread +42.9s.
Azorse_TV same day, same shape (V −39.4s back / A +7.1s fwd → +467ms
audio-early). Mechanism, fixture-reproduced (fx-wclose = V−6.02s@115 /
A+6.02s@115.35 over live UDP — the exact live signature: one jump line,
"partial flush (only video crossed)", "[PTV-AGLUE] +6596ms above 1000ms cap",
no second jump line, −6.0s added desync by silencedetect landmark
accounting): a >1s jump on a SECOND stream arriving while the disc buffer is
ACTIVE gets no detection (the !b->active gate) and is left to classification,
which borrows the first stream's bases; on a mirror/asymmetric event the
partner's post-jump position lands NEARER THE OLD base → its stepped packets
are misclassified OLD and DELETED, and the per-packet continuity-ref update
(last_dts_us) has already advanced onto the stepped timeline → post-flush the
step is invisible to detection FOREVER. FIX = while the buffer is active, a
dense stream with no new base whose OWN delta exceeds the 1s threshold AND
whose borrowed classification would NOT tag it NEW gets its own bases
recorded via ptv_disc_detect_jump — its stepped packets then classify NEW,
the stream transitions, and the flush handles the event as both-crossed
(tree 2b: video defines the timeline, the mismatch registered for the audio
content path). Gated on the would-be misclassification, so every ordering
classification already handles (TruBLU symmetric rewinds, forward-forward
pairs — δ-swept 350/400/420/435/450/520ms incl. AAC-audio variants, all
detected) keeps byte-identical behavior AND log lines. fx-wclose after the
fix: jump-on-stream-1 line, single both-crossed flush (+6.040), expected
step +12.492s registered and AGLUE-matched, silencedetect-verified 12.492s
pad, added desync −20ms (source post-event shift S=+12.04s carried exactly).

(7) LAYERA SHARED FLUSH — asymmetric-event invariant fix (pre4;
ptv_disc_flush). THE INVARIANT (owner-mandated): "after any input event, the
output's A/V alignment must equal the source's post-event alignment. Latency
may be retained; relative A/V offset may never be." A stateless player gets
this for free; LAYERA's stateful per-flush erase preserved it only when video
and audio jumped by the same amount in the same flush cycle. Live evidence
(2026-07-13 01:01, Curiosity provider playout jump, two boxes at the same
minute): Curiosity_Now/cor-1 — video jumped +14.181s, flush
applied_offset=-14.148s (vid only); 0.6s later audio jumped +15.176s (past
the 500ms buffer timeout, so the events did NOT pair), second flush
applied_offset=-15.155s (aud only) — each stream erased its OWN jump and the
~1.0s A-vs-V jump difference was FROZEN into the output for 8.5h,
viewer-visible desync with every counter clean.
PATRIOT-Curiosity_Channel/cor-2, same minute: audio +15.864s FORWARD, video
−15.811s BACKWARD; flushes applied aud −15.832 / vid 0.000. Design: dense
flushes within PTV_PAIR_WINDOW_US (5s) are ONE source event and every dense
stream gets the event's VIDEO-derived offset (video is the house-clock
anchor; prog_off/SCTE ride the video timeline) — one offset can never change
relative A/V alignment. The A-vs-V jump difference is NOT erased: it
surfaces as an audio label step routed to the existing CONTENT machinery
(pre5 correction — the pre4 text claimed "AGLUE gap-pad within its 1000ms
cap", which was WRONG for backward steps: AGLUE relabel-ERASED those, the D1
defect below; since pre5 the flush registers the step so AGLUE APPLIES it in
every direction — forward = aresample pads, backward = aresample drops,
above the AGLUE cap = aresample=async hard pad/drop — bounded convergent,
never another per-stream erase). Pairing
covers all three orderings via a decision tree (documented at
ptv_disc_flush): video-first (Curiosity — audio-only flush INHERITS the
event's video offset), audio-first (PATRIOT class — audio flushes with a
provisional own offset and is RETRO-CORRECTED onto the video timeline when
video's flush arrives in the window), and same-cycle full flushes (audio
shares video's applied offset directly). New [PTV-GLUE] "paired flush"
ledger line logs the mismatch the shared offset avoided baking in
(shared_offset= / av_mismatch= / -> audio content path), emitted exactly when
the shared offset overrode a stream's own butt-joint. TruBLU-equivalence
guarantee: offset disagreement ≤ PTV_PAIR_EPS_US (500ms) is flush BOOKKEEPING
(duration-estimate overhang ~20ms, trailing-OLD discard holes ~100-400ms of
interleave), not a source A-vs-V jump difference — in that band the
production-proven audio-preferred butt-joint is kept byte-identical (equal
deltas ⇒ per-stream-identical behavior, log-line equality; the invariant
holds in the band regardless, since ONE offset is applied to all dense
streams either way — the band only picks which content machinery absorbs the
bookkeeping residual). Above the band (live cases: 1.0s, 30.8s) video defines
the timeline. Sparse SUBTITLE/DATA/SCTE-35 keep the prog_off path untouched;
scte35_rebase_pts_adjustment byte-identical. PTV_NO_SHARED_FLUSH=1 reverts
to the per-stream erase. Gates (A/B vs pre3): invariant fixture (V+14s/A+15s
0.6s apart, live-UDP single-input encode across the jump, pts-origin-corrected
xcorr oracle) — pre3 bakes ≈+1s, pre4 ≤±60ms added desync; PATRIOT variant
(A+15s fwd / V−15.8s back) same bar; audio-first ordering same bar; symmetric
+15s and TruBLU −900s/−30s rewinds — LAYERA jump/flush lines and hs/hsres
log-equivalent to pre3, added desync ≈0 both binaries; pts-spacing flatness
<1µs/frame outside the event bucket; item2 count+genuine at pre3 numbers;
tier-1 = the known legacy fails only.

(7b) SHARED-FLUSH REVIEW-ROUND FIXES (pre5; ptv_disc_flush + audio_feed) —
an adversarial review of pre4 CONFIRMED three defects empirically; all three
fixed and re-gated A/B vs pre3:
  D1 — mirror-signed mismatch erased by AGLUE (invariant still broken for
  av_mismatch in (−1000ms,−500ms), video jumping FURTHER forward than audio):
  the routed backward label step hit AGLUE's 0.9.16.4 relabel-ERASE and landed
  audio on the pre3 butt-joint while the "paired flush" ledger claimed
  success (fx-mir2: V+15.0s@125.3 / A+14.2s@126.1 → pre4 == pre3 == +760ms
  baked). FIX = a demux→audio EXPECTED-STEP handshake: when a shared flush
  routes a mismatch it REGISTERS the per-track step (value + 10s wall
  deadline; _Atomic pair in Input, demux writes value-then-deadline release,
  audio thread acquires — the house_skew/disturb_epoch publish idiom) via
  ptv_pair_expect(); AGLUE consumes a matching arriving step (asymmetric
  window [−250ms,+500ms]: flush-borne steps arrive exact to −32ms, a
  retro-corrected step merges with the flush's forward discard hole, +456ms
  measured) as a REAL alignment step — APPLIED, logged
  "matches the shared-flush expected step ... APPLIED", never erased.
  Unregistered (plain source) backward steps keep the erase rule
  byte-identical; forward-path behavior unchanged (annotation only).
  D2 — re-inherit hole, WORSE than pre3: decision 3a inherited
  pair_vid_off_us even when the stream had ALREADY applied the event's offset
  (pair_has recorded but never consulted; same hole reachable through 2d).
  fx-dbl (mirror event + independent audio −2s wobble 2s later): pre4
  inherited −14.980s for the wobble → −14.8s desync, ~17s of audio destroyed
  (pre3: clean +2.0s butt-joint). FIX = pair_has is now CONSULTED: a crossing
  set whose streams all already applied is a NEW INDEPENDENT event (3c —
  plain butt-joint, pair state untouched); 2d retro-corrects only
  pair_prov (provisional) streams, never finalized ones; and the pairing
  window CLOSES as soon as video has defined the offset and every flowing
  dense audio stream has applied it (completion close). The header's "false
  pairing is benign by construction" claim was falsified and rewritten to the
  actual guarantee: each stream applies an event's offset AT MOST ONCE per
  window and a completed event cannot be paired with; the inherently
  ambiguous case (video-only crossing + a first independent audio crossing
  inside the 5s window) remains indistinguishable from the genuine Curiosity
  ordering, and a false inherit there costs an audible aresample convergence
  proportional to the disagreement.
  D3 — prog_off double-bump on split-cycle events (pre-existing, exposed by
  the split orderings): the flush persist added applied_offset to prog_off on
  EVERY nonzero flush, including the audio-only inherit flush → SCTE-35/
  DVB-sub timing moved ~2× the offset on split events. FIX = prog_off is
  gated on has_vid (same gate as disc_resid_us): sparse rides the VIDEO/
  program timeline and moves exactly once, at video's own flush; an
  audio-only UNPAIRED event moves no video labels and now moves no sparse
  timing either (the pre-pre4 audio-only bump was the same latent bug —
  deliberately fixed unconditionally, i.e. also under PTV_NO_SHARED_FLUSH).
  KNOWN BOUND (copy-only audio): a copy-passthrough audio stream (e.g. AC-3
  -c copy) has no content machinery — a large BACKWARD routed correction on
  such a stream compresses into the demux_pass monotonic-DTS clamp until real
  time catches up (labels held, content squeezed against the clamp). Dense
  transcoded tracks (the production posture for the primary audio) are
  unaffected; documented as a bound, not fixed.
  GATE-2b EQUIVALENCE, stated precisely: for symmetric events (TruBLU +15s /
  −30s / −900s classes) pre5's APPLIED OFFSETS are byte-equal to pre3's
  ([PTV-LAYERA] flush applied_offset= values); buffered-PACKET COUNTS in the
  flush lines may differ by a few packets (wall-clock window jitter between
  runs), which is run noise, not behavior. Re-gate results (A/B vs pre3
  79e941d313, committed pre5 binary): see the commit message of the pre5
  commit for the full matrix (fx-mir2 D1, fx-dbl D2, SCTE split-event D3,
  gate-1/PATRIOT reproduction, audio-only event, plain −300ms backward step
  erase intact, spacing/item2/tier-1).

(6) TRACK STEERS THROUGH THE RESAMPLER, NEVER LABELS (pre3; audio_drain_fg +
audio_feed). Production proof (2026-07-13, live grids): the mv audio-follow
PLL's TRACK integrator actuated by RE-STAMPING output labels (af_applied_us
moved `want = opts + applied` every frame). The PCM stayed byte-clean, but the
output AAC pts spacing stretched by +19..+158 ms/min during integration
episodes — and PTS-honoring players chase that drift with their own rate
correctors = clearly audible warble ("guitar-effect distortion",
owner-confirmed at the exact drift-episode timestamps). rc builds (no TRACK)
measure EXACTLY 21.333ms spacing forever; pre2 with PTV_NO_PLL_TRACKUP=1
(TRACK dead) is also flat and owner-confirmed clean. Conclusion: label
re-stamping is a FORBIDDEN actuator. pre3 ports the single-input AVLOCK
mechanism to the mv TRACK: the rate-clamped integral trim accumulates into a
per-track af_steer_us added to the pts of frames FED INTO the -af graph, so
aresample=async realizes it as bounded sample insert/drop (10ms/s clamp, well
under async=1000's ~20.8ms/s soft authority and far under min_hard_comp —
inaudible), while output stamping stays `want = opts + af_applied_us` with
af_applied_us changing ONLY at ACQUIREs (discrete, logged, rare): between
acquires the label stream is perfectly uniform. The measurement loop removes
the injected steer from the sink pts before vring pairing (like single-input
removes house_skew), so it reads the TRUE post-steer offset;
d(offset)/d(steer) = −1 (documented at the pairing site). The pre2
[PTV-TRACKUP] direction-aware anti-windup is retired with the label actuator
(TRACK no longer touches `want`, so the monotonic-guard pin cannot eat the
integrator). PTV_NO_PLL_TRACKUP=1 now disables the steer-TRACK entirely
(acquire-only, labels flat, zero steer) — the grids' current production mute
keeps its exact meaning. (B) vlag bias audit — NO centering change shipped: the
vring writer records first-display at the tick boundary (compositor
`vring_put(..., mv_tick_us(c, tick))`), but the residence pop gate already
centers display quantization around the due schedule (a frame pops at the
first tick within HALF a tick of its due time: `hnow + half < res_due` holds
it back, so display−due ∈ [−T/2, +T/2)), and h0-at-display zeroes the anchor
frame's vlag exactly. Empirically (3 identical TRACK-muted clean 2x1 runs):
the static offset is run-dependent (+16 / +50 / +60-70 ms), not a constant
+half-tick — it is anchor-phase + buffer-depth DC, i.e. REAL display latency
the audio should (and now does) follow, plus slow ±1-tick quantization wander
that the ACQUIRE tick floor (1.5 ticks) rejects and the steer trims as a
bounded, sub-perceptual rate. (C)
[PTV-ACOMP] visibility: always-on app-layer proxy for swr hard-compensation
triggers — a graph-input pts step >25ms (post-AGLUE, post-AVLOCK/steer: the
stream the resampler actually sees) logs `[PTV-ACOMP] aN(inN) input pts step
+Xms — swr hard compensation likely (click risk)`, rate-limited ~1/10s per
track, with a cumulative per-track counter surfaced as acomp= on the PLL diag
line. Gates (A/B vs pre2, 2x1 jitter grid): pts-spacing flatness 20min — pre3
worst 30s-bucket mean dev +0.0005us/frame (startup bucket +0.95us from one
+1.4ms anchor-settle step, present in both builds) with the steer demonstrably
active (a1 steer ramped to +1.2s following the stall-jitter vlag); pre2 =
18/40 buckets on a0 and 40/40 on a1 over the 5us bar, worst +131us/frame ≈
+369ms/min stretch — the production warble signature reproduced and
eliminated. Shifted-source (+300ms): converges via ACQUIRE + steer trim,
output labels flat (worst bucket +0.95us), 0 clicks in the quiet-block scan
(pre2 same fixture: 4 alternating pad/drop ACQUIREs + label stretch to
+69us/frame). item2 count 300s: 0 ACQUIREs (bar ≤9, no alternation). item2
genuine: 8s-outage bank captured in 2 ACQUIREs, flashbeep tail median +0.3ms.
tier-1 = the 4 known legacy fails only. ACOMP fixture (+50ms mid-stream audio
pts step): fires exactly once at the step, silent on the clean sibling track
and on clean smooth runs (the only organic firings were real AGLUE GAP
loop-seam pads — correct).

(5) [PTV-TRACKUP] DIRECTION-AWARE TRACK ANTI-WINDUP (audio_drain_fg, B3 TRACK
branch): the 1.0.1-pre1 grid soak showed item (2)'s dead-band killed the 42ms
quantization-snap class but NOT the acquire rate (~41-44/h, strict pad/drop
alternation at ±63ms, `applied` toggling one step forever). Local repro (2x1
grid, PTV_AVSYNC_PROBE) localized the real cause upstream of the dead-band:
the TRACK integrator's symmetric N3 anti-windup made the monotonic-guard pin
an ABSORBING state — the first advance-direction step leaves `want` a
sub-frame amount under the dense line af_last_out+nb, the deficit never decays
(both sides advance at the same rate; measured guard +1/frame, 51k fires in
20min), and TRACK is dead for the rest of the run, so every correction fell to
whole-frame ACQUIREs whose ≤½-frame residual ±1-tick vlag quantization
re-crossed the threshold from the opposite side = the limit cycle. Fix: allow
POSITIVE (delay-direction) steps while pinned — they repay the label deficit
and re-close the loop; negative steps stay blocked (true windup; advancing
audio = content drops = ACQUIRE's job). PTV_NO_PLL_TRACKUP=1 reverts. Gates:
jitter fixture 51→8 ACQUIREs/20min (falsification: fix binary + revert env →
54, causal); item2 count suite 9→0; shifted-source flashbeep tail
+1848→+954ms; tier-1 = the 4 known legacy fails only. Soak note: acquire
counts on disturbance-heavy channels may legitimately RISE (acquires now do
real work); watch the alternation signature and guard growth (+1/frame = the
bug, bounded bursts + plateaus = healthy). Known asymmetry by design:
audio-early errors converge ~0 via TRACKUP; audio-late residuals can park in
(−60ms, 0] (below the acquire tick floor, advance-TRACK blocked by the pin) —
a stable −40ms on [PTV-AVSYNC] is the tradeoff, not a regression.

(4) REANCHOR2 DEBOUNCE (compositor_thread): the P2 h0-re-anchor's shift
(−sk + tick) was computed from ONE instantaneous displayed-frame label, so a
single corrupt PTS — one frame with a mangled PTS but intact DTS sails through
the demux discontinuity layer (which watches DTS) — inflated the shift by its
full excursion and displaced the whole slot's h0 (transient audio-early until
the PLL healed). Now each slot keeps a 5-deep ring of its evaluated sk samples:
fire only when ≥3 of the last 5 evaluated ticks (including the current one)
held sk < −threshold, and size the shift from the MEDIAN of the qualifying
samples; the ring re-debounces after each fire. A one-tick corrupt label is
1-of-5 → ignored; a genuine video-ahead excursion persists across ticks and
still re-anchors within 5 ticks. PTV_REANCHOR2_INSTANT=1 reverts to the
single-sample fire. Gate: 2x1 live mv with one +2s-PTS-corrupted video frame
(DTS intact) in in0 — rc fires "[PTV-REANCHOR2] in0 tick=971 video-ahead → h0
+2000ms" on the single frame; fixed ignores it (0 fires); genuine class
(file-input unpaced mv, decoder outruns the house clock) still fires on both
builds (rc 32+6-suppressed, fixed re-anchors within 5 ticks of each
excursion); tier-1 identical.

(3) ANCHOR HEAD-FILL (audio_anchor_and_feed): when the source's audio HEAD is
missing at birth — first kept audio starts >200ms after h0, or the pre-h0 ring
overflowed (kept head ≠ true head) — the output track's first packet sat at
PTS = first_audio−h0: PTS-coherent but first-packet-MISALIGNED for naive
consumers (RAV mv 2026-07-07: +2058ms, the suspected app-visible audio-early).
Now the anchor synthesizes silence covering house 0 → first_audio−h0 in the
SOURCE domain (first kept frame's rate/layout/format, labels stepping
seamlessly into the real head) and pushes it through the normal feed path, so
the encoder emits audio from ~PTS 0 and the graph/PLL/gates see an ordinary
continuous track. Capped at the pre-h0 ring's own time span (aq_prehold ×
frame-dur, ~5.5s default); one [PTV-ANCHOR] headfill line. next_pts and
dbg_first_src are seeded at the FILL start so the swr path and the async-pad
span accounting stay coherent. PTV_NO_ANCHOR_HEADFILL=1 reverts. Gate: source
with the audio PID stripped for its first 3s — rc: output first audio packet
+2.699s after first video (ANCHOR first_audio-h0=+2720ms); fixed: first audio
pkt 0.000 vs first video 0.011 ("headfill 2720ms silence, 128 frames, cap
5461ms" logged) and the REAL content still starts at 2.732s (silencedetect) vs
rc's 2.699s first packet = content↔PTS mapping unchanged within one frame
quantum; PTV_NO_ANCHOR_HEADFILL=1 reproduces the rc birth exactly (+2.699s
head gap, no headfill line). Tier-1 identical.

(2) MV PLL ACQUIRE TICK-QUANTIZATION DEAD-BAND (audio_drain_fg B3 controller):
the vlag half of the measured offset is quantized to the house video tick (the
vring records first-display output times on tick boundaries), so at 25fps the
measurement quantum (40ms) EQUALS the base acquire threshold — the PLL
hard-snapped on its own quantization noise, alternating ±42ms pad/drop every
12-60s per slot (live grids on the rc run: ~939-1511 ACQUIREs per 22h). Fix:
(a) acquire threshold floored at 1.5× the house tick (AudioState.tick_dur_us,
wired at setup from out_fps — the house tick is global across slots, the same
axis the compositor measures every slot's vlag on), so a ±1-tick reading can
never clear it; (b) SUSTAINED-OFFSET requirement — fire only after the |EMA|
stayed above threshold for 3 CONSECUTIVE completed debounce windows (~2s
continuously large; the window counter resets the moment |ema| falls under
the threshold). TRACK path untouched. PTV_ACQ_INSTANT=1 reverts to the
single-window fire (the tick floor stays). Gate: 2x1 mv fixture, in1 through
stall_send jitter (0.7s stall / 5s), 600s — see commit/report for rc-vs-fixed
ACQUIRE counts; genuine-offset check (in0 sender killed 8s mid-run, real bank
forms) still converges and the flash+beep tail reads aligned; tier-1 identical.

(1) AUDIO DECODE-DEATH TOLERANCE + WATCHDOG [PTV-ADEC]/[PTV-ADECWD] (branch
audio-batch): a hard `avcodec_receive_frame` error in audio_thread was `goto done`
= silent permanent track death (Pure Flix 2026-07-08: ONE corrupt-PCE AAC event
killed the track for 14h; video survives identical storms via concealment).
Now: (a) hard decode errors are TOLERATED unconditionally — dropped + counted
(dec_errs) + AGLUE-style rate-limited WARNING (10 lines/10s + rolling summary);
send_packet hard errors (where eager decode surfaces most single-frame AAC
errors — previously swallowed silently) share the same counter/log. (b) decode-
death WATCHDOG: packets arriving but ZERO decoded frames for 45s wall → reopen
the decoder from ist->codecpar exactly as transcode() setup built it (swap only
on successful open, retry next window on failure). Anchor/pts_set state is
PRESERVED — mid-run recovery, the track's timeline continues, aresample absorbs
the dead span like a source gap; if the reopened decoder emits different params
the [PTV-AFMT] hysteresis+rebuild reconfigures downstream. PTV_NO_ADECWD=1
disables the watchdog only. Also: audio_push now DROPS a decoded frame with no
timestamp (garbage-tail decode next to a tolerated error) — un-stamped frames
cannot be content-anchored and previously rode through the graph into a
timestamp-less packet = mpegts non-monotonic-DTS EINVAL = mux-thread death =
whole-rung wedge (measured on the first fixed-build gate run; rc never hit it
only because the thread died at the first error). Gates (local UDP fixtures,
cinestar-AAC 100s loop): (1) death: 6s glue-corrupt ADTS window (valid frame +
garbage tail per packet → errors surface at receive_frame) — rc: audio 469
pkts/10s until t≈26 then 0 FOREVER, zero log lines; fixed: 468-469 pkts/10s
through the window and to end-of-run, 10 [PTV-ADEC] lines (rate-limit cap).
(2) watchdog: 55s all-frames-corrupt window (errors at send, zero frames) —
exactly one "[PTV-ADECWD] no decoded frames for 45s with packets arriving —
decoder reopened (#1, errs=2114)", audio continuous; with PTV_NO_ADECWD=1 the
same run logs ZERO ADECWD lines (revert verified). (3) AGLUE regression:
audio-only −300ms label step @32s — buckets/verdicts identical rc vs fixed
(the step is absorbed at the demux layer per 0.9.18.5; no AGLUE verdict on
either build). Tier-1 fail set identical to baseline.

## 1.0-rc1 (2026-07-10) — file split (movement-only decomposition of ptvencoder.c)

No behavior change — pure code movement (v1-cleanup-plan §7). The ~6.5k-line
`fftools/ptvencoder.c` monolith is decomposed by thread-ownership domain into:
`ptvencoder.h` (shared types + extern decls + cross-file prototypes),
`ptvencoder_clock.c` (house clock / output_thread ladder, encode_push, the
house-rate-correction ladder, content_index, ptv_empty_watch),
`ptvencoder_demux.c` (demux thread, demux_unwrap, LAYERA ptv_disc_*, DUKF,
SCTE-35 rebase, rate_estimator_feed, demux_dispatch), `ptvencoder_audio.c`
(audio thread: feed/anchor/drain, AGLUE, AFMT rebuild, audio-follow/B3 PLL,
build_audio_filter), `ptvencoder_mv.c` (compositor thread + slate/black
helpers), `ptvencoder_gate.c` (delivery gate dlv_*, cushion_escalate/CushionRt,
resolve_cushions, push_frame_q, watchdog_thread), `ptvencoder_legend.c` (help
text + log legend); `ptvencoder.c` keeps main()/env parsing, decode_thread +
filter-graph builders, transcode() wiring, mux_thread, plan resolution and the
vring probe helpers. Every line moved verbatim; the only code deltas are
`static ` keyword removals on symbols that became cross-file (extern'd in
ptvencoder.h) and the removal of the now-redundant in-file build_audio_filter
forward declaration. Build wires the new objects via `OBJS-ptvencoder` in
fftools/Makefile. Pre-split state is tagged `v0.9.18.7-monolith`.

## 0.9.18.7 (2026-07-09) — env tiering (21 internalized) + hs/hsres split + log promotions

Logging/config-surface only — byte-identical control behavior is the gate; no control
path reads anything new.

(1) ENV TIERING (implementation-map PART 3): the 21 single-read debug envs that never
moved off their defaults in production are internalized — getenv deleted, value frozen
at the production default, static kept with an "internalized 0.9.18.7 (was PTV_X)"
comment. Frozen: GENLOCK_MAX_PPM=300ppm(Q20 314) / GENLOCK_REJECT_PPM=700ppm(Q20 734;
the reject>=2*max invariant now holds statically, 734>=628) / GENLOCK_WINDOW_MS=3000 /
GENLOCK_EMA_SHIFT=6 / GAP_MIN_MS=700 / AGLUE_MAX_MS=1000 / DISCONT_MS=1000 /
DISCONT_BACK_MS=80 / PROGOFF_DEBOUNCE_MS=1000 / DUKF_ESCAPE_MS=5000 / DUKF_MIN_MS=1000 /
H0_REANCHOR_MS=120 / AF_ACQUIRE_MS=100 / AF_RATE_MS_S=10 / PLL_EMA_SHIFT=7 /
PLL_TAU_MS=5000 / PLL_ACQUIRE_MS=40 / PLL_ACQUIRE_N=32 / PLL_REFRACTORY_MS=12000 /
PLL_NOISE_K=3 / PLL_DEV_SHIFT=9. Setting any of them is now a silent no-op (channel
configs that still export them are harmless by construction). NOT touched: all PTV_NO_*
reverts, PTV_DIAG/PTV_LOG_TS, the 9 tuning knobs, compat no-ops, injectors
(PTV_PLL_TESTNOISE_MS/PTV_WRAP_GUARD_S/PTV_SLOW_US/PTV_BANK_DECAY_S/PTV_AVSYNC_PROBE),
PTV_AGLUE_MS, PTV_NVENC_SERIALIZE/REG_CAP, and the post-map reverts
PTV_LAYERA_FULLSKIP / PTV_NO_CADDISARM.

(2) hs/hsres SPLIT (reporting only): hs= conflated real retained latency with
erased-discontinuity bookkeeping — a LAYERA jump-to-live erase makes the post-glue
labels continuous, so the stall's dup-ratcheted skew never re-syncs and parks in hs
permanently (In-Touch analysis). New ledger DemuxArgs.disc_resid_us =
Σ(−applied_offset) over ptv_disc_flush erases that shifted the VIDEO label stream
(has_vid only; audio-only partial glues excluded). Printed as an ADJACENT field
(`hs=+Xms hsres=+Yms`), not as an hs sub-component: every erase shifts the hs reading
by exactly −applied_offset vs raw labels, but "hs−hsres = real hold" is only valid for
wall-tracking label streams (a label-repeating source, e.g. a loop seam, moves hsres
without any hold change), so presenting Y inside hs would mislead. Read it by TREND:
hs growing in step with hsres = erased-discontinuity residue; hs growing with hsres
flat = real retained latency. hs itself is UNTOUCHED (same expression, same consumers —
AVLOCK/copy-path still read *house_skew directly). Multiview gets the same treatment:
per-slot sk= rides the same erased label stream (sk = mv_tick − (disp_src − h0)), so
the slot line gains /skres= from the same per-input ledger.

(3) LOG PROMOTIONS (rare events, PTV_DIAG→always-on WARNING): [PTV-REANCHOR2] (mv h0
re-anchor) and [PTV-PLL] ACQUIRE (bank snap drop/pad — already hard rate-limited by
the 12s post-acquire refractory, ≤1/12s per track by construction; no extra limit
added). Message text unchanged. REANCHOR2 got the AGLUE-style rate limit (4 lines/10s
per slot + suppressed-count summary): MEASURED on a file-source (unpaced) mv smoke it
refires every tick (~30 lines/s, decoder outruns the house clock and each +1-tick
landing is re-passed immediately) — live mv is paced so it stays rare there, but the
promotion must not be able to flood; re-anchors still apply, only lines are capped.

Legend: hsres=/skres= entries + internalized-envs note added; Reverts list unchanged
(nothing on it was internalized). Docs: analysis/ptvencoder-usage.md env section notes
the internalization.

Gate: build clean, -version 0.9.18.7 @54b760ba5e; tier-1 fail set identical to
baseline {t0_smoke, t1_audio_discont, t1_cc_extraction, t1_hw_reconfig}; 120s live UDP
mirror A/B vs 0.9.18.6 (cinestar loop, x264 1-rung) — trajectories equivalent (async
EMA decay −132→−38 new vs −131→−37 old-with-envs, dup=0, rho zero-mean, dlvhold
~2.6s band), hsres= present; env-freeze A/B (old binary WITH PTV_DISCONT_MS=1000
PTV_GENLOCK_WINDOW_MS=3000 PTV_PLL_TAU_MS=5000 vs new with no env) — identical
trajectories; seam fixture (tsp --infinite native-PTS 30s sample → −29.984s
backward jump per seam; NOTE: ffmpeg -stream_loop adds file duration per loop =
CONTINUOUS ts, so send.sh alone produces NO seams) — new binary: 5 glues, hsres steps
exactly −30016ms per glue (= −applied_offset), hs=+0 flat, dup=0; old binary same
feed: hs=+0 flat = accounting untouched. mv smoke: skres= prints per slot; REANCHOR2
limiter caps the file-mv flood (71 lines vs ~30/s unbounded, "146 more suppressed"
summaries roll correctly).

## 0.9.18.6 (2026-07-08) — R3+R4: estimator/house-rate state into per-input/per-house structs

Pure-motion refactor (no behavior change intended; this bump exists so the soak build is
banner-distinguishable from 0.9.18.5). RateEstimator (incl. the former g_src_rate_*/g_cf_*
atomics) now lives per-input in the Input struct; HouseRateState (rho servo, occ EMA,
reprime state) is owned at transcode() scope and shared by the rung set via VideoCtx.hr —
the same pattern as h0/house_skew. house_rate_corr_ppm() gains const RateEstimator*.
All _Atomic types, orderings, seeds, and formulas moved verbatim; multiview semantics
unchanged (estimator is only fed in single-input live mode). Closes the last file-split
prerequisite.

Gate: tier-1 fail-set identical; WUCR A/B rho trajectory + cf-lock schedule identical;
escalation fixture event-sequence identical; deep-preroll fqhw plateau identical;
adversarial review COMMIT-READY (byte-identical substantiated at every access site).
Live gate = 24h cor-3/live-transcoder soak (cross-thread atomics moved — the one class
where fixtures are weakest; watch wucr_rho/cf/async parity vs 0.9.18.5 baselines).

## 0.9.18.5 (2026-07-07) — sub-1s "no-owner band": shared-amount absorber owns it under LAYERA

Fixes the In-Touch_+ audio-late accumulator (+620ms/3h, +1477ms/26h measured live; full
root-cause: analysis/ptvencoder-intouch-desync-analysis.md). Under g_layera the demux
absorber was skipped for ALL super-threshold (>80ms) jumps, but LAYERA itself only claims
>1s — so a both-stream backward step in the 80ms..1s band had NO packet-layer owner:
video became house_skew ratchet/decimation while AGLUE RELABEL-erased audio, and AVLOCK
re-injected the video conversion into audio → the same source event actuated TWICE on
audio = audio permanently late ~step-size per event. The skip is now scoped to jumps
LAYERA will actually claim (>PTV_DISC_THRESHOLD_US, same comparison as
ptv_disc_detect_jump); sub-1s falls through to the proven §5.A.2 shared-amount absorber,
which erases the step identically on both streams before house clock/AGLUE/aresample see
it. PTV_LAYERA_FULLSKIP=1 restores the old posture (A/B / rollback).

Fold-ins: (a) ptv_disc_flush shifts stream_state[].last_dts_us by applied_offset — kills
the phantom re-detect/flush (applied_offset=-0.000s + ~50ms hold) after every glue;
(b) video_fwd_us stamped before the LAYERA skip so the audio gap discriminator's
vcrossed signal is truthful under g_layera. Adversarial-review disclosures: (b) is
outcome-invariant coupling, not zero coupling — when video crosses first in a
whole-program splice, a later >1s audio forward jump's is_gap flips 1->0, but both
routes end at absorb_done unabsorbed and LAYERA claims the glue either way (residual =
log line + disturb_epoch bump source). PTV_LAYERA_FULLSKIP is NOT byte-equivalent to
0.9.18.4: both fold-ins stay active under it (hygiene-only; the A/B arm restores the
accumulator mechanism faithfully, but do not expect the phantom -0.000s flush lines to
reappear). And sub-1s backward events now bump disturb_epoch (PLL re-acquire) via the
restored absorber body — the proven g_layera=0 posture, previously silent under LAYERA.

Gate: F1 fixture (both-stream −300ms steps, flash+beep ruler) — HEAD shows the exact
+301ms/event staircase, fixed build flat [−32,+30]ms; F4 (3× ~6s real wall stalls) —
≥1s LAYERA path byte-identical per-event deltas vs HEAD, one flush per event (HEAD: 2,
phantom); AGLUE regression (audio-only −300ms) — absorber owns it on the new default,
RELABEL fires unchanged under FULLSKIP; regression tier-1 set identical.

## 0.9.18.4 (2026-07-07) — M6: one video packet rate, derived from out_fps

The seconds->video_q-packets conversions used three constants (bank 35/s, deep-preroll
side-car 60/s, deep-prime out_fps). Now ONE rate: CushionPlan.vid_pps = ceil(out_fps).
Audio sizing keeps its own 50/s — that is an AAC frame rate (48kHz/1024 ~= 47/s), not a
video rate, intentionally not unified.

MEASURED CORRECTION to the plan's premise (59.94fps fixture, A/B vs pre-M6): the old bank
packet count is consumed as a BOOLEAN (arms blocking-push), so the 35/s value was inert;
and default capacity (videoq 512 + frame_q) already holds ~11.2s @59.94 — both builds
retained a 9.2s bank fine. The real fixes here: (a) the [PTV-BURSTY] advisor recipe now
recommends a correct PTV_VIDEOQ for fast channels (was ~42% under at 59.94); (b) live
channels' video_q is auto-sized to hold the FULL bank ceiling (closes the one exposed
corner: 59.94fps at the 12s ceiling needed ~720+ pkts vs 512+frame_q ~= 11.2s); (c) the
deep-preroll side-car uses the exact rate (was pessimistic 60/s — now mutually consistent
with deep_prime's own sizing).

Gate: 59.94 escalation fixture — new build retains 12.1s actual >= 9.2s target with the
ceiling-sized queue, overshoot-retention drains at ppm scale as designed; regression
tier-1 set identical; 29.97/25fps sizing arithmetic unchanged by construction
(ceil(out_fps) reproduces the old effective numbers there).

## 0.9.18.3 (2026-07-07) — M5: cushion tier changes reach the live delivery gates

The adaptive GROW/SHRINK arms raised/restored only the GLOBAL delivery cap; the per-rung
gates latched their cap at init, so a RAISED-no-bank channel (5 of 56 on cor-3 at audit
time) kept its gate at the LEAN cap — on a real video-encoder wedge it force-released held
audio ~3s early (plan §3.5; the last of the "one queue forgot" class). GROW/SHRINK now run
the same live gate-cap write the BANK arms have always done (live base + armed bank margin),
inside cushion_escalate()'s mutex. New PTV_DIAG line [PTV-GATE] logs every gate-cap rewrite
with its arithmetic.

Gate: fixture shows the write composing correctly under GROW-with-armed-BANK
(caps -> 15.3s = base 6.0 + bank 9.3 on the live gate); escalation-sequence fixture
byte-identical to M3; the cap-respecting RELEASE path is unchanged code production-proven
by every BANK escalation. A true encoder-only wedge is not reproducible host-side
(process freeze ages all clocks together and the resumed encoder clears the stall before
a drain observes it) — release-timing delta is expected to show as absent early
dlvforced on wedges of RAISED channels in the fleet.

## 0.9.18.2 (2026-07-07) — M4: multiview primes with the resolved preroll

The compositor re-read PTV_PREROLL_MS with a 350ms fallback that predated v0.9.1's genlock
default (1000ms) — plain mv invocations primed with a third of the intended cushion (plan
§3.6, the last un-resolved cushion consumer). Now reads CushionPlan's resolved value;
explicit PTV_PREROLL_MS wins exactly as before.

Fixture A/B (2x2 grid, 4 live UDP 25fps inputs, x264): old = one slot 5 startup starvation
dups + slots born misaligned (sk -74/-53ms, permanent, and per-slot audio follows it);
new = sv=0 all slots, sk=+0 all slots, dlvhold ~1.6->2.4s (deeper hold, by design).
Composite dup= reads higher purely because aligned slots hold on the SAME tick (uniform
cadence repeat) instead of staggered — slot-level content is identical-or-better.

## 0.9.18.1 (2026-07-06) — M7: cadence-evidence pulldown disarm (AWE clicking)

Measured (test-results/pulldown-trap/ + cor-1/cor-3 log correlation): AWE's encoder emits
unreliable RFF flags — solid-bogus segments (rff on EVERY frame of 29.97 real-time content;
contained by content-projected residence, unchanged) AND >=8-frame flag DROPOUTS mid-film.
Flag-only disarm (window==0) then drained frame_q ~6f/s (29.97 house vs ~24 AU/s film — no
cushion offsets a rate deficit) until the next flag run re-armed: dup bursts + aresample
hard-comps = the audible clicking (cor-1 AWE 14:00-15:00: queue pinned 1-3f, +1900 dups,
async +-1900ppm).

Fix: disarm additionally requires CONTENT-RATE evidence — fresh-frame source-spacing EMA
(tau ~8f) at <= tick*9/8. Film pacing (~41.7ms) rides dropouts armed ("[PTV-PULLDOWN] rff
flags dropped out at film pacing — staying armed" + dropouts-ridden count at disarm); a real
film->video transition disarms within ~10-15 frames (few extra pd holds, benign). Arm logic
unchanged. PTV_NO_CADDISARM reverts.

Fixture A/B (synthetic soft-telecine + 12s flag dropout + real-time tail, x264 --pulldown 32):
old = disarm at every dropout, dup=100; new = armed through dropouts, disarm on real-time
evidence, dup=0.

## 0.9.18 (in progress) — consolidation toward 1.0-rc

Implementation map: `analysis/ptvencoder-0918-implementation-map.md`. Step 0 (this commit),
observability only — zero behavior change:

- **`fqhw=` stats field** (closes #19): deepest any frame queue has ever been. The 2026-07-06
  fleet measurement + code trace showed per-process VRAM is set by the frame_q CUDA pool
  HIGH-WATER (one catch-up burst fills a rung to `g_frameq_cap` and the pool keeps it forever),
  NOT by the cushion tier — three live escalations moved GPU/RSS memory by zero. AUTO-BANK
  banks compressed CPU packets by design; no structural fix needed or taken.
- **[PTV-AGLUE] flood rate-limit**: an Azorse-class label flood (source audio labels striding
  ~6× content = one verdict/frame ≈ 8 lines/s indefinitely) now logs 10 detail lines per 10 s
  window + one suppression summary (net ms). Verdicts still apply to every frame.
- **NVENC registration-cache startup guard** (0.9.16.5 postmortem): warn when
  `PTV_FRAMEQ` + in-flight margin exceeds the registration cache (512 with v2 patch 0003,
  or `PTV_NVENC_REG_CAP`) — the config that reproduces the fleet-wide RM rwlock spiral.

Steps R1+R2 (pure code motion, zero behavior change; gated on identical regression set +
live ρ/cf traces):

- **R1** — the demux estimator's function-local statics hoisted into a `RateEstimator`
  singleton; the clock-follow latch into `HouseRateState`.
- **R2** — the house-rate correction ladder extracted as `house_rate_corr_ppm()` (its
  signature declares the ladder's complete inputs) and both demux-side rate sensors as
  `rate_estimator_feed()`. Prerequisites for per-input instances (R3/R4) and the 1.0-rc
  file split.

## 0.9.17.1 (2026-07-06) — audio path self-heals when an undecodable source recovers

Azorse TV (live incident): the source intermittently emits broken 7.1-signaled AAC that NO
decoder setting can decode (verified: default AND -strict 1 both fail; ffmpeg's log shows the
same errors). When ptvencoder STARTED during a broken phase, it built the audio path from the
never-initialized decoder params (rate 0) → graph AND swr init failed → the track was skipped
PERMANENTLY — audio never returned even after the source healed (ffmpeg recovers per-packet).
The known "audio-init race" backlog item, observed live.

Fix (app-layer): init failure is now retry-pending, not terminal — the tracked input params are
seeded with an impossible rate (-1) so the FIRST cleanly decoded frames route through the
existing [PTV-AFMT] hysteresis (5 stable frames) and rebuild the full -af path with real params;
the AFMT rebuild also drops its old `was_fg` gate so a track that never had a working graph
still gets one; a NULL-swr guard makes the dead-path window crash-proof. Validated on a
dead-then-healing fixture (audio payloads corrupted for 60s then clean): init-fail logged,
[PTV-AFMT] -1Hz→48kHz rebuild at heal, output audio present from the heal point.

Note: while the source is IN a broken phase there is still no audio — that part is upstream's
to fix; the encoder now rides through it and recovers on its own.

## 0.9.17 (2026-07-06) — dead-code removal + logging cleanup (1.0 train, behavior-neutral)

~330 lines of closed-investigation scaffolding deleted (1.0 review §4; every removed path was
default-off env-gated → output-neutral by construction; build-verified per family):
- **Φ suite** (~170): PTV_PHI1/PHIAV/PLL/PHI2/DRIFTPROBE/PHI1_RAMP/FREECNT — sensor block, mux
  wire-PLL hooks, globals, env; AVLOCK gate simplified. EXACTTICK closed this investigation.
- **PTV_AVTRIM** (~75): the actuator was never built (all 3 candidate signals proved blind);
  the vring A/V probe STAYS but loses its AVTRIM-only wall[] column (vring_put/lookup simplified).
- **PTV_RATE_LOCK** integral servo (~26, proven-bad WUCR ancestor), **PTV_ATRACE**,
  **PTV_TICK_ADJ_US** (falsification-only; 4 pacing expressions simplified), **PTV_H0_DELAY_MS**.
- Dormant B3 fields (g_pll_startup_us/g_pll_acquire_k set-never-read; AudioState pll_t0_us/
  pll_arm_until_us/pll_disturb_seen/disturb_epoch — demux-side disturb_epoch/house_disturb STAY,
  they feed the estimator freeze), dead singles (dbg_dec_sum, PTV_DISC_DROP_KF_TO_US, cf_skips),
  repo-root stale test binaries.

Logging (owner-flagged):
- **Stripped the stray "ptvencoder: " prefix** from the remaining [PTV-*] event lines — the tag
  is the identifier; grep patterns should match the bare tag.
- **[PTV-CLOCK] estimator acquire-progress chatter → PTV_DIAG** ("X/N windows accepted"; on
  chronically wandering sources it never durably locks by design and the line was permanent
  noise ~15-25/h). FOLLOW/release + unlatch events stay always-on.
- **PTV_AGLUE_MAX_MS default 900→1000**: closes the 900ms-1s orphan band (aglue stood aside,
  LAYERA blind, aresample silently followed).

Deferred to 0.9.18 (consolidation): env-surface tiering (~35 knobs → constants) — same lines as
the statics→structs work, keeps this release small and provable.

## 0.9.16.5 (2026-07-06) — SCALE FIX: NVIDIA RM-lock contention (the full-migration overload)

Full cor-1 migration (~56 channels) overloaded the box while the same channels ran fine under
ffmpeg (load 25 vs 270+, per-channel CPU 1.4×, ALL excess in sys time). Root cause measured on
cor-3 (perf: osq_lock = 32% of box CPU; callgraph ioctl→rwsem_down_write_slowpath; live kernel
stacks of the six per-rung threads all in os_acquire_rwlock_* [nvidia]): contention on the
NVIDIA driver Resource-Manager rwlock, in a feedback spiral —

  RM contention slows encode → frame_q backs up to its 160-frame cap (measured 56/56 channels
  pinned) → the working set of CUDA buffers cycling through NVENC exceeds libavcodec's
  64-entry registration cache → EVERY frame evicts+re-registers = 2 RM WRITE-lock ioctls per
  frame per rung (~20k/s box-wide) → contention worsens. Invisible at 3 channels, cliff at 56.

Two independent, env-gated fixes:
- **B1 (libavcodec, rides the new v2 0003-nvenc patch): registration cache 64 → 512**
  (MAX_REGISTERED_FRAMES, nvenc.h) so the deepest cushion (PTV_FRAMEQ cap 160 + in-flight)
  re-registers nothing in steady state. PTV_NVENC_REG_CAP=64 restores byte-identical upstream
  eviction for A/B. Registrations map already-allocated pool VRAM; entries are small records.
- **B2 (ptvencoder.c, opt-in): PTV_NVENC_SERIALIZE=1** — one process-wide mutex around the
  rung threads' video-encoder calls (encode_push), cutting this process's concurrent RM-lock
  callers 6→1 (ffmpeg's single encode thread at sys=5% is the existence proof). Pacing, PTS
  math and the delivery gate are untouched; the gate drain runs OUTSIDE the lock so a full
  mux_q can never stall sibling rungs. Default OFF until soaked.

Verify (same numbers that exposed it): perf osq_lock share, box sys% (target ≈5%), per-channel
%CPU ≈ ffmpeg's ~50%, wucr_buf returning from 160f to the ~30f target, graduated ramp on cor-3
(3→10→20→40→56). Secondary (NOT the gap, deferred): ptvencoder-added futex ~500-900/s from
queue hops; the "mystery" ~660 nanosleeps/s are NVIDIA-driver backoff inside encode calls and
should collapse with the contention.

## 0.9.16.4 (2026-07-05) — HOTFIX: [PTV-AGLUE] forward steps are GAPS, not relabels

- **Live failure of the 0.9.16.3 verdict rule within the hour of deploy (AWE Plus):** its audio
  gaps are cut UPSTREAM, so the stream arrives flowing continuously — no wall pause at our end —
  and the wall-continuity discriminator classified 4 forward gap steps (+87/+384/+85/+426ms,
  splice pairs) as RELABELs, erasing +983ms in 16 s and putting audio visibly in front of video.
  Owner caught it live; the event log made the wrong verdict diagnosable in minutes (these
  events were fully invisible before 0.9.16.3).
- **Corrected rule, direction-asymmetric:** BACKWARD steps → RELABEL erased (unambiguous —
  content cannot be negatively missing; this is the real −9.5 ms/h audio-early accumulator fix,
  A/B-validated: −308 ms permanent without glue → −10 ms with). FORWARD steps → GAP always:
  labels kept, aresample pads — the pre-glue behavior that handled AWE's gaps correctly for
  weeks. Wall-clock continuity is NOT usable evidence for forward steps; padding is faithful for
  real gaps and latency-neutral for a genuine forward relabel (the source's own return step
  cancels it).
- Deploy note: any `PTV_AGLUE_MS=0` emergency override set for 0.9.16.3 should be REMOVED with
  this version — =0 also disables the backward (accumulator) fix.

## 0.9.16.3 (2026-07-05) — the lip-sync accumulator fix ([PTV-AGLUE]) + birth log ([PTV-ANCHOR])

- **[PTV-AGLUE] symmetric audio label-step glue — the AWE-class slow lip-sync accumulator,
  mechanism MEASURED and closed.** Instrumented 3-act step-fixture runs ([PTV-ASTEP] in-pts
  camera + [PTV-AFLOW] sample ledger) plus raw-wire pts scans (`ffprobe -fflags nofillin`)
  proved the disease is an ARCHITECTURAL inconsistency, not any single component: **video
  label steps are structurally erased** by the house clock (output is stamped by frame count —
  fixture boundary 1, a +467 ms video pts step: dup=0, output unchanged), while **audio label
  steps were silently followed** by `aresample=async` (fixture boundary 2, +465 ms audio pts
  step: ~450 ms of silence padded, flash+beep residual +471 ms PERMANENT, zero log lines).
  Any source event that relabels tracks asymmetrically — or out-and-back — therefore banks a
  permanent A/V offset equal to the audio step, invisible to every internal metric (avoff=0,
  async ~0, the sub-1s band where the demux absorber is LAYERA-disabled and LAYERA is blind).
  Fix: at `audio_feed`, a raw-label step beyond `PTV_AGLUE_MS` (default 60 ms, 0 disables) gets
  an explicit logged verdict — **RELABEL** (wall-clock delivery kept flowing → erase the step
  into a per-track glue offset, matching the video side) vs **GAP** (delivery gapped ~the step →
  real missing content, labels kept, aresample pads — same logic as the v0.8.2 gap
  discriminator). Backward steps are always relabels; steps above `PTV_AGLUE_MAX_MS` (900 ms)
  are logged and left to the >1 s discontinuity layer. Detection runs on PRE-AVLOCK labels so
  LAYERA/house_skew actuation can never masquerade as a source step.
- **[PTV-ANCHOR] birth-relationship log (always-on, owner-requested):** h0 anchor (first decoded
  video frame) + per-audio-track `first_audio-h0` offset with pre-anchor drop counts
  (`dropped_pre_h0`, `ring_dropped`). A Zimbo-class startup-structural offset (fresh restart
  already ~−1.1 s, internals flat forever after) is visible in THIS line, not in any drift
  sensor.
- Kept: the PTV_DIAG-gated [PTV-ASTEP]/[PTV-AFLOW] instrumentation that localized the mechanism
  (in-pts/sink-pts step cameras + cumulative in/out sample ledger with 5 s cadence).

## 0.9.16.2 (2026-07-05)

- **Defensive: drain a parked pulldown lookahead in the normal pop path.** If cadence ever
  disarms with a frame still in `nextf`, it previously sat orphaned until the next arm promoted
  it stale (out-of-order emission + a one-tick house-skew spike the audio path samples via
  AVLOCK). Rare-path guard, NOT a lip-sync fix: a 46-flap flash+beep A/B on a synthetic
  soft-telecine flapping fixture (x264 --pulldown 32 segments alternating with native 29.97 —
  the AWE flag-dropout profile) measured **byte-identical A/V alignment with and without it**
  (+42.8/+41.9 ms pre/post in both arms, 318 events each) — **flap transitions are A/V-neutral,
  disproving pulldown flapping as the AWE lip-sync cause**. The AWE audio-early offset
  (~−408 ms measured at 46 h uptime; owner: visible after ~24 h) is under investigation as a
  slow accumulator — time-series tool: `test-scripts/repro/awe-drift-point.sh`. Fixture
  generator: scratchpad make-flapfix.sh (soft-telecine SEI via x264 CLI; flash+beep ruler).

## 0.9.16.1 (2026-07-04) — stability release, part 2

- **Sparse-PID wrap guard** (1.0 review §3.2): a PID silent for more than HALF the 33-bit wrap
  period (13.26 h @90 kHz) aliased the ±half unwrap heuristic BOTH ways — a no-wrap gap >13.26 h
  read as "late pre-roll" (−2^33 → the PID lands 26.5 h in the past → `demux_pass` drops every
  later packet FOREVER), and ≥1 wraps crossed during the silence read as small deltas (the +2^33
  silently missed → same landing). SCTE-35 quiet overnight/weekend = the realistic victim on
  months-scale uptimes. Fix: past the half-period wall threshold, RE-ANCHOR by wall projection —
  choose the wrap count landing the packet nearest its wall-expected position (a live mux stamps
  a resuming PID with the current STC, so projection is exact to clock-ppm ≪ half; handles any
  number of missed wraps). Below the threshold the delta branches are provably always correct —
  zero change to normal operation. Always-on `[PTV-DISCONT] re-anchored after N.Nh silence
  (±k wraps)` line; `PTV_WRAP_GUARD_S` overrides the threshold (TEST ONLY). k-arithmetic
  unit-checked (0/±1/±2 wraps, ±30 min projection error); live-path A/B with a 10 s test
  threshold on DVB-sub gaps: fires with k=+0 (no-op), health + sub passthrough identical to
  control.
- **Delivery-cap ratchet fixed** (1.0 review §3.3, found independently by 3 of 4 review agents):
  adaptive-cushion GROW added `(raised−base)×tick` to `g_delivery_cap_us` (+ maxq) but SHRINK
  never restored it — daily grow/shrink cycles ratcheted the gate's video-stall force-release
  ceiling ~+3 s per cycle FOREVER (months → minutes of held audio + tens of MB per rung when a
  real wedge finally happens). SHRINK now subtracts the exact GROW amount; `g_delivery_cap_us`
  is now `_Atomic` (was a plain cross-thread int64: output-thread writer, demux readers). maxq
  intentionally stays as a high-water backstop (RAM materializes only while holding, and the
  restored cap bounds that duration).

## 0.9.16 (2026-07-04) — stability release, part 1

- **MULTIVIEW MEMORY LEAK FIXED — one AVFrame shell (448 B) leaked per slot per tick.** The
  compositor's per-slot graph feed cloned a frame shell each tick and relied on
  `av_buffersrc_add_frame()` to dispose of it — but that call consumes only the *reference*
  (struct reset, still caller-owned), so on every success the shell leaked: 4-slot grid ×
  30 ticks/s × 448 B ≈ **193 MB/h**, 2-slot ≈ 97 MB/h. Exactly matches the cor-2 fleet
  measurement (big mosaics 175–240 MB/h, small 85–125, 2:1 class ratio = slot count;
  single-input unaffected — its feed reuses a long-lived struct correctly). **The leak was
  historically masked by sync_check restarting mosaics daily; 0.9.12.1 stopped those restarts,
  making this the #1 uptime bound (~4 GB/day/mosaic).** Confirmed with macOS `leaks` on a live
  local 2×2: 11,835 leaked 448-byte allocations growing at ~120/s (= 4 × 29.97). Fix: free the
  shell after the add (reference consumed on success; frame untouched on error). Found during
  the 1.0 stability review (analysis/ptvencoder-v1-cleanup-plan.md §3.1).
- Help text: escaped the `%` in the PTV_NO_CLOCKFOLLOW line (invalid printf conversion) and
  updated its stale 0.3% figure to the 0.9.15.5 threshold (0.5%).

## 0.9.15.5 (2026-07-04)

- **Clock-follow arm threshold 3000 → 5000ppm (owner-approved).** NewsNation's transport clock
  WANDERS −700..−3400ppm and chattered arm/release across the old 3000 line (~15 events/day,
  ±0.3% pace steps — harmless but noisy, and follow demonstrably isn't load-bearing there:
  the channel ran equally perfect unfollowed on WUCR + decimation). Follow now engages only
  for the genuinely-broken-clock class it was built for (the +12000ppm relay-fault class);
  release stays <2000 (wider hysteresis). Estimator, freeze, and unlatch logic unchanged.

## 0.9.15.4 (2026-07-04)

- **Log legend caught up to 0.9.14/0.9.15 (owner-requested; doc-only, no behavior change).**
  New `-stats` fields documented: `cf=` (coarse source-clock estimate, `?` unlocked, frozen on
  BURSTY) and `decim=` (surplus-cadence decimation — steady even accrual is CORRECT and
  perceived speed is always 1x). New "health events" section: [PTV-BURSTY] per-minute stall
  status, [PTV-CUSHION] tier/BANK moves, [PTV-CLOCK] arm/release + estimator lifecycle,
  [PTV-EMPTY] starvation episodes. Defaults block updated v0.9.10→v0.9.15 (adds delivery gate
  mv, residence, auto-bank, clock-follow, decimation + their PTV_NO_* reverts); tuning adds
  PTV_CUSHION_MAX_MS.

## 0.9.15.3 (2026-07-04)

- **Unique TV pause/fast-forward REGRESSION fixed — decimation cursor + estimator bursty-freeze.**
  First bursty-channel encounter of 0.9.15.x (glo-1 Unique TV, 10h45m): `dup=615288` ≈
  `decim=613220` = 53% of ALL output, a ~6s pause(+dups)/fast-forward(3x pops) cycle, with
  `cf=+28450ppm` LATCHED and clock-follow pacing +2% fast. Three-link chain: (1) the coarse
  estimator locked onto burst-aliased windows (HLS-clump DTS advance) and the 0.9.15.1-widened
  reject band then held it there forever; (2) clock-follow armed on the bogus offset — a
  structural +2% over-consumption that drained the auto-bank 0.9.14.2 had validated on this
  very channel; (3) each starvation dup bumps `last_vpts` one tick past content (the monotonic
  guard, by design), so the refill clump all read as "surplus" to the decimation check —
  decimation ate the very latency the bank retains, and the pair oscillated forever. Fixes:
  **(a) decimation compares against `last_content_vpts`** — the content index of the last REAL
  frame emitted (dups don't advance it): post-stall refills are new content, play at 1x, latency
  retained (the AUTO-BANK posture); catch-up fast-forward is gone BY CONSTRUCTION — decimation
  can only ever skip frames mapping to already-displayed content, so perceived speed is always
  exactly 1x. The <=3 pops/tick stays as a loop bound only (a 50fps feed into a 25 house = every
  other frame skipped = correct conversion, still 1x). **(b) The coarse estimator FREEZES +
  RESETS while the auto-bank is armed** (the BURSTY classifier is precisely the "these windows
  are not a clock measurement" signal), and clock-follow force-releases — re-acquires from
  scratch only if the bank decays away. **(c) Stuck-latch unlock**: post-lock, if >75% of ~2min
  of windows are rejected, the LOCKED estimate is what's wrong (an honest source accepts nearly
  all post-0.9.15.1) — unlock and re-acquire. NewsNation (smooth surplus, never banks, never
  dups) is untouched by all three. Interim channel mitigation until deploy:
  `PTV_NO_CLOCKFOLLOW=1,PTV_NO_DECIMATE=1` = exact 0.9.14.2 behavior.

## 0.9.15.2 (2026-07-03)

- **CADENCE DECIMATION: surplus real-frame sources** (`PTV_NO_DECIMATE` reverts; `decim=`
  counter in stats). The 0.9.15.1 `cf=` readout on live NewsNation showed **-823ppm locked** —
  the transport clock is TRUE, so clock-follow (correctly) stayed dark and the real fault
  surfaced: wall-timed measurement (509 frames / 20.0s wall, DTS span 19.92s) proves the source
  delivers a wandering **~25.3-25.5 REAL frames per second, consistently stamped, while
  declaring 25/1**. (The original "+1.2% fast clock" wire read was stamp SPACING over a packet
  count — it cannot distinguish clock offset from surplus cadence; `cf=` can, and did.) Surplus
  cadence can't be rate-followed (output would wander with it) — the frames must be decimated
  by CONTENT: in the normal emit pop path, a popped frame whose `content_index` does not
  advance past the last emitted tick is surplus — pop through to a fresher one (<=3 pops/tick,
  bounded). The output samples the source's own timeline at exactly house rate, so lip-sync is
  exact by construction; frame_q stays level (consumption self-adapts to the true delivered
  cadence), hs stays flat, aresample goes quiet. The single-input mirror of the 0.9.13 mosaic
  per-slot multi-pop. Can never fire on <=house-rate sources (their content indices always
  advance). Validated on a +1.8% surplus fixture (setts ts x1000/1018 sent plain `-re`; SPS
  still declares 25 — needs the new cmd-single.sh `FPS=25` override because avg_frame_rate
  probes 305/12): house 25/1, `decim=` accruing evenly ~27/min (= the surplus, exactly),
  dup=0, hs=+0ms flat, cf stayed <+2100ppm (clock-follow dark, as it must be).

## 0.9.15.1 (2026-07-03)

- **CLOCK-FOLLOW convergence + observability fixes** (first NewsNation deploy didn't arm in
  4min and was silent about why): (1) the post-lock outlier-reject band was ±3000ppm, but the
  EMA sits at only ~72% of a true offset at lock — every honest window of a clean +12000ppm
  source then exceeded the band and the estimate deadlocked below truth; band now ±8000ppm
  (still rejects burst-alias spikes; max honest gap for the ±2% cap is ~5500). (2) The stats
  line now shows ` cf=<ppm>` whenever notable (`?` suffix = not yet locked), and an always-on
  breadcrumb reports "N/M windows accepted, ema X" every ~3min while unlocked — estimator
  starvation is never silent again. Re-validated on the +1.2% fixture: armed at lock,
  converged past the old deadlock point, health flat.

## 0.9.15 (2026-07-03)

- **CLOCK-FOLLOW: follow a large verified source-clock offset** (`PTV_NO_CLOCKFOLLOW` reverts;
  single-input live only — a mosaic has one output clock and N source clocks, and its slots
  already absorb fast sources via 0.9.13 per-slot residence decimation). NewsNation measured at
  the wire: PTS advance 25.305 fps from a stream declaring 25.0 = a +12,200ppm transport clock
  (relay/playout fault, provider won't fix). The WUCR servo pegged at its +-0.6% gentle limit ->
  frame_q pinned full forever (also the 2.2GB VRAM high-water), hs climbing, aresample churning
  at +-1% (audible). Now a PARALLEL coarse FLL (same unbiased sub-window rate as the v0.9.0
  estimator, but +-3% envelope, own +-3000ppm outlier reject, 60s lock — the tight FLL keeps its
  +-300ppm crystal guards for genlock pacing) feeds the servo, which FOLLOWS offsets beyond
  +-3000ppm (hysteresis release <2000, cap +-2%): output pacing and PCR run at the source's true
  rate — receivers slave to PCR as with any PCR-locked feed — buffers stay level and audio drops
  to a steady soft resample. Film-in-NTSC can never arm it (film DTS advance is realtime; the
  estimator reads ~0 — the 0.9.10.1 content-vs-clock discrimination, by construction).
  `[PTV-CLOCK]` logs arm/release; PTV_DIAG line gains `cf=<ppm>/<locked>`. Validated against a
  clean +1.2%-clock fixture (setts-retimed -re + wire-restore bsf; note: burst_send's byte-budget
  pacing is NOT a clock-offset fixture on VBR files): armed at lock, fps 30.5 = source pace,
  dup=0, hs flat, async=+0ppm.

## 0.9.14.2 (2026-07-03)

- **AUTO-BANK: audio_q sized like the deep preroll (the THIRD and last sizing side-car).**
  Second live deploy (Unique_TV, 0.9.14.1): video stayed perfect but audio still clicked —
  PTV_DIAG showed `adrop` ~25/s: a 7s delivery clump slams ~330 audio packets into the
  demux->audio queue, which was still PTV_QDEPTH=48 deep unless the manual PTV_PREROLL_MS
  path resized it. Now sized for the bank ceiling with the manual path's own formula
  (~50 pkt/s x ceiling + margin => 648 @ 12s), live runs only. Root lesson recorded: the
  manual PTV_PREROLL_MS env never worked by the prime alone — it also resizes video_q, the
  delivery-gate FIFO, and audio_q at startup; the runtime bank had to replicate ALL THREE
  (0.9.14 video_q, 0.9.14.1 gate, 0.9.14.2 audio_q). Validated under 7s clumps with diag:
  adrop=0, async=+0ppm, bank at target. Acceptance metric set for bursty channels is now:
  dup + drop + async + ADROP (diag).

## 0.9.14.1 (2026-07-03)

- **AUTO-BANK audio-path sizing** — the deep-preroll path's own sizing rules, applied
  automatically (owner: "same system as PTV_PREROLL_MS, just automatic sizing"). First live
  deploy (Unique_TV) healed the VIDEO completely (dup 397/9min -> 0, hs=+0) but audio kept
  clicking (async swinging +-1000ppm): with a 10s bank the delivery gate holds ~470 audio
  packets steady and a burst clump surges it to ~800 — past the old maxq=512 backstop ->
  back-pressure -> demux audio drops -> resampler compensation. The hold-FIFO backstop is now
  1024 by default and auto-sized per gated track for gate-cap + bank-ceiling + clump surge
  (~50 pkt/s x 20s), exactly as the manual deep-preroll sized itself; nodes are per-enqueue so
  the generous backstop costs nothing. Validated at the 12s ceiling bank under 8s clumps:
  async=+0ppm at every sample (the live channel swung +-1000ppm).


## 0.9.14 (2026-07-03)

- **AUTO-BANK: the runtime cushion escalation for bursty channels** (`PTV_NO_AUTOBANK` reverts;
  ceiling `PTV_CUSHION_MAX_MS`, default 12000 — owner-set: >12s stalls are upstream incidents to
  surface, not absorb). The 0.9.10 adaptive cushion lives in frame_q (DECODED frames) and maxes
  at ~4s — structurally too shallow for HLS-burst channels with 6-8s gaps (Unique_TV/ZOE class),
  which until now needed the manual `PTV_PREROLL_MS/PTV_VIDEOQ` recipe. Now the demux BURSTY
  detector escalates at runtime: on >=3 stalls >=1.5s per 60s, or a single stall >=3s, the bank
  target becomes 1.5x the worst observed stall (capped). Arming flips the master rung to the
  deep-prime BLOCKING push, so each stall's own latency is RETAINED as a compressed-packet bank
  in video_q (~KBs) instead of draining — the channel self-heals within a stall cycle or two,
  no restart, no fill artifacts. Growth is self-limiting: once bank >= gap, stalls stop starving.
  The per-rung delivery-gate cap rides the bank (audio waits out long stalls with video; gate
  cap_us is now runtime-atomic). Retires after 6h without qualifying stalls (`PTV_BANK_DECAY_S`
  test hook). Stats gain ` bank=actual/target ms` while armed. The [PTV-BURSTY] env-recipe
  advisory now fires only in the one case left for a human: bank at its ceiling and still short.
  `video_q` default 256 -> 512 (bank headroom; compressed packets, negligible memory). Explicit
  `PTV_PREROLL_MS` deep primes keep working and pre-fill at startup as before. Single-input live
  only (mosaic slots ride 0.9.13 cadence-residence starvation-slip; a per-slot mv bank is future
  work if ever needed).

## 0.9.13 (2026-07-03)

- **Per-slot CADENCE RESIDENCE in the compositor** (`PTV_NO_RESIDENCE` reverts). A slot is now
  consumed at its SOURCE rate: the next frame pops only when the previous frame's
  content-projected residence has elapsed on the house axis (EMA-smoothed content deltas —
  never raw per-frame deltas, which are jittery on real interlaced feeds and caused the old
  content clamp's stutter regression; the clamp stays opt-in and unchanged). Effects:
  - A rate-mismatched slot (25fps in a 29.97 mosaic — GB News class) holds a regular 5:6
    cadence instead of draining its buffer at house rate and living at the empty boundary,
    so clumped SRT/HLS arrival is absorbed by the buffer instead of showing as
    freeze-then-1.2x-fast batching. On display the due time re-bases with
    max(due, now − half-tick): a starvation deficit becomes constant slot latency (like a
    matched-rate slot's jitter buffer), NEVER fast-motion catch-up.
  - A high-rate slot (59.94 in a 29.97 house) pops multiple due frames per tick (≤4) and
    displays the newest — clean 2:1 decimation instead of hold-queue overflow.
  - Matched-rate slots are untouched by construction (due advances exactly one tick per frame).
  - Occupancy servo: residence trimmed proportionally (max ±2%) toward the primed jitter depth,
    so long-term consumption equals arrival even if the cadence estimate is biased (the
    single-input WUCR lesson: proportional, small, capped). Target clamps below the valve.
  - Pressure valve: a ≥75%-full hold queue bypasses the gate (self-corrects a wrong estimate);
    a valve-forced pop RE-BASES the schedule instead of advancing it (accumulating ratcheted
    the schedule +1.0-1.6s inside the first second of a backlogged start).
  - Startup backlog trim (live only): after preroll each slot's hold queue is trimmed to the
    primed depth — a join can dump seconds of banked frames at once (deep UDP socket buffer
    read in one burst), and a jitter buffer must ACQUIRE at its target depth; the excess is
    stale latency (measured: occ pinned at the valve from tick 0 without this).
  - Residence holds park the frame in `pending`, so the existing "deliberate pacing must not
    ratchet audio skew" rule applies unchanged.
  - Validated (local 2x2, VT mirror; slot0=25fps CFR, slot2=29.97 CFR, YDIF repeat analysis
    on decoded quadrants vs PTV_NO_RESIDENCE controls): repeat-gap regularity 4-6x better
    (gap_sd 2.8-3.8 vs 14.6 in every control), matched slot pd=0 and repeats at content
    baseline, per-slot sk bounded (+0 smooth; burst deficit converts to CONSTANT latency,
    +2.3s stable, vs unbounded ratchet pre-servo), pd=4.4/s on 25-in-29.97 slots = the exact
    5:6 conversion rate; with a 4.5s prime the bursty slot runs sv=0 after acquisition.
- **Discontinuity events log ALWAYS-ON** (were PTV_DIAG-only — on single-input AND multiview,
  so production logs were silent no matter how many glues fired; TruBLU's ~15-min splices have
  been absorbed invisibly all along). `[PTV-LAYERA] jump/flush` and `[PTV-DISCONT] absorbed /
  audio GAP` now print unconditionally at INFO — they are rare (few/hour worst case) and
  operationally meaningful. The verbose [PTV-QSNAP] queue dumps stay diag-gated. Verified with
  the send-jump harness: a +30s injected splice logs jump+flush (applied_offset=-29.98s) with
  no PTV_DIAG; behavior itself is unchanged (identical outcome counters diag vs not).
  Each flush also emits `[PTV-GLUE]` — running per-input source A/V mis-mux stats
  (per-glue vid_err, mean/max |err|, >100ms count) — the LAYERA-retirement decision data:
  if real glues show |err| ~0 over days, the simpler per-stream absorber suffices and the
  LAYERA state machine can go; persistent 100ms+ errors mean LAYERA is actively correcting
  mis-muxed splices the absorber would leak into audible audio steps.
- **Multiview stats-line parity**: the mosaic line now matches single-input
  (`frame= fps= time= dup= drop=` + `dlvhold=/dlvforced=` gate readout; size/bitrate/speed/
  genlock dropped per the v0.9.10 rationale) plus per-slot
  `inK:qdrop/corrupt/pd/sv/sk` — `pd` = cadence holds (NORMAL for a rate-mismatched slot),
  `sv` = genuine starvation dups, `sk` = the published per-slot audio skew (ms).
  `-log-legend` documents the mv line.

## 0.9.12.1 (2026-07-03)

- **Delivery gate default-ON for multiview** (`PTV_NO_DELIVERY_MV` reverts; `PTV_DELIVERY_MV`, the
  old opt-in, is now a harmless no-op). The wire skew on an ungated output equals the CURRENT
  video in-process hold: the muxer interleaves by DTS but waits only max_interleave_delta (200ms)
  for the late stream, so video held in-process (frame_q occupancy + ~1s NVENC steady, several
  seconds during post-stall catch-up on bursty slots) lands on the wire out-of-order behind
  already-written audio. cor-2's downstream sync_check (first-50-packets
  `D = video_last_pts - audio_last_pts`, restart at |D| > 2s) measured D = -0.6..-5.9s on the
  ungated mosaics and restart-looped them 12-67x/day. Single-input never showed it because the
  gate ships there since v0.7.0. With the gate, audio holds until the encoder's video front
  reaches its DTS → wire D ≈ -0.1s. Player lip-sync was never affected (PTS mapping correct);
  this fixes wire STAGING. Local 2x2 A/B (VideoToolbox mirror, sync_check's exact probe):
  gate-on D = -0.05..-0.08s flat across normal, 3s-primed, and 4s-burst-slot runs, fps=30 dup≈0
  drop=0 (no pipeline disturbance); the [PTV-BURSTY] advisor fires per-input on mosaics.
  (Local controls can't reproduce the production magnitude — the VT video path holds only
  ~100ms; the -0.6..-5.9s figures are the production measurement itself.) The hold-FIFO
  backstop auto-sizes by audio-track count (each track fans into every rung's gate: a 2x2 mosaic =
  4 AAC x ~47pkt/s x 3s cap ≈ 570 > the 512 single-input default; explicit PTV_DELIVERY_MAXQ wins).

## 0.9.12 (2026-07-03)

- **MV-EXACTTICK** (`PTV_NO_MV_EXACTTICK` reverts): the compositor's MEASUREMENT axes (B3 PLL vring
  sensor, per-slot sk/house_skew, h0 anchor, wall pacing, content clamp, vout probe, stats) now use
  exact-rational tick-us via `mv_tick_us()` instead of tick x integer `tick_dur_us`. The integer axis
  ran +10ppm fast at 30000/1001 (-20ppm at 59.94), so the per-slot audio followers ENFORCED ~36ms/h
  audio-late (~72ms/h audio-early at 59.94) onto the wire between PLL re-acquires — observed live as
  the Salem-slot sawtooth on the 59.94 mosaic (accumulates through long splice-free program blocks,
  snaps to zero at each break). Splice-heavy slots reset too often to show it. The PLL itself is
  correct and stays; this fixes its reference ruler. Audit:
  analysis/ptvencoder-0911-multiview-tick-audit.md. NOTE: the PTV_TICK_ADJ_US diag accelerator now
  skews PACING ONLY (an accelerator inside the measurement axis would re-create the bug).
- **[PTV-BURSTY] advisor**: demux-side detection of HLS-burst-over-SRT delivery (>=3 completed
  video-arrival stalls >=1.5s per 60s = periodic pattern; single outages never trip). Logs one
  WARNING per minute with the sized, copy-pasteable channel-environment recipe
  (PTV_PREROLL_MS="N",PTV_VIDEOQ="M"; 1.5x worst observed gap, capped 30s) and stays SILENT when
  PTV_PREROLL_MS already covers the observed gaps. Validated: fires under pulsed droughts, silent
  when configured.
- Docs: version history extracted to this file; --help gains the environment-variables section;
  stats legend documents pd=.

## Pre-0.9.12 history (extracted verbatim from the source header)

```
#define PTVENCODER_VERSION "0.9.12-dev" /* 0.9.11 (telecine-aware emit, 2026-07-03): honor repeat_pict — during
                                    23.976-film-in-29.97 (2:3 soft pulldown; AWE movies) a flagged frame OCCUPIES
                                    its content-projected extra ticks via a 1-frame lookahead sharing the stamping
                                    arithmetic (content_index()); repeat_pict only ARMS the mode (>=3 progressive-
                                    rff of last 8). Film segments: consumption==supply -> no starvation dups
                                    (irregular stutter GONE), hs pinned 0 (aresample hard-comp clicks GONE),
                                    proper 2:3 wire cadence, servo/cushion quiet. New pd= counter (cadence holds)
                                    split from dup= (health). PTV_NO_PULLDOWN reverts. Design:
                                    analysis/ptvencoder-0911-repeat-pict-design.md. */
                                    /* 0.9.10.1 (film-cadence hotfix, 2026-07-02 late): (1) REPRIME state machine —
                                    an engagement is hard-capped at 10s with an UNCONDITIONAL 300s cooldown (the
                                    0.9.10 "continuing" clause let occupancy oscillating around the trigger re-arm
                                    forever: AWE 23.976-film segments [2:3 pulldown, ~24 AU/s — CONFIRMED by live
                                    telecine dissection, repeat_pict on 51% of frames] pinned the house at 0.77x
                                    for whole movie blocks -> downstream underrun). (2) Sustained positive servo
                                    authority capped +1.5% (pre-0.9.10 proven level): NEVER rate-match a content-
                                    rate deficit — film-in-NTSC dups ARE 3:2 pulldown; real clock offsets are
                                    ppm-scale. (3) PTV-EMPTY frame_q: per-episode lines only >=2s; sub-2s episodes
                                    -> one 60s summary line (film segments spammed a line every few seconds).
                                    0.9.11 TODO: honor repeat_pict in the emit (flagged frame = 1.5 ticks) so film
                                    consumption matches supply — no starvation/dups/spam at all. */
                                    /* 0.9.10 (adaptive cushion + proven-base defaults, 2026-07-02): (1) ADAPTIVE
                                    frame_q cushion — two discrete targets (BASE=resolved preroll ~1s, RAISED=
                                    PTV_CUSHION_MS default 4s); grows on 2 starvation episodes (>=200ms) within
                                    60min, shrinks after 6h quiet; fill/drain are LAZY via the servo gentle zone
                                    (+/-0.6% above the base floor) so transitions never jerk delivery; logs
                                    [PTV-CUSHION], -stats shows cushion=. PTV_NO_ADAPTIVE reverts. (2) WUCR +
                                    LAYERA + REPRIME now DEFAULT-ON (proven production posture; PTV_NO_WUCR/
                                    PTV_NO_LAYERA/PTV_NO_REPRIME revert); reprime rate-limited (1 per 5min) and
                                    triggered on the BASE floor, not the raised tier. (3) frame_q capacity default
                                    160 (slots only; PTV_FRAMEQ overrides). (4) PTV-EMPTY polish: video_q/mux_q
                                    lose the misleading chronic heartbeat (empty is their healthy state); frame_q
                                    watch runs ungated and feeds the adaptive cushion. LAYERA logic UNTOUCHED. */
                                    /* 0.9.9 (EXACTTICK, 2026-07-02): video content index stamped at the EXACT
                                    rational frame rate (was: divide by integer-us tick_dur_us -> ~10ppm mapping
                                    compression at 30000/1001 -> chronic audio-behind lip-sync drift +36ms/h on
                                    NTSC channels, zero at 25/50fps; found by 4-agent audit, confirmed by 6h
                                    oracle regression +42..52ms/h vs +36 predicted). PTV_NO_EXACTTICK reverts;
                                    PTV_TICK_ADJ_US=+N accelerates the old bug for falsification. */
                                    /* 0.9.8 (deep frame_q cushion, 2026-07-01): PTV_FRAMEQ raises the decode->output jitter-buffer cap (default 48) so a deep PTV_PREROLL_MS can hold a ~3-4s post-decode cushion — rides out an AWE ad-break decode-rate DIP without frame_q draining -> no house dup-fill -> no house_skew step. Default 48 = byte-identical. */
                                    /* 0.9.7 (audio filtergraph reconfig, 2026-06-29): rebuild the -af graph/swr when the SOURCE audio changes channel-layout/rate/fmt mid-stream (e.g. stereo→mono at an ad-splice) — fixes permanent audio loss; hysteresis ignores transient splice flips. Ported from legacy 0003. Output stays pinned stereo/48k. */
                                    /* 0.9.6 (WUCR proportional ρ servo, 2026-06-29): occupancy-locked house rate via a PROPORTIONAL controller (ρ=Kp·err) — kills the integral servo's ±7-13k ppm limit cycle; ρ parks at −(source ppm) so it doubles as a per-source rate readout. PTV_WUCR=1. */
                                    /* 0.9.5 (genlock phase-2a — LONG-BASELINE rate, 2026-06-27): the real cure
                                    * for the runaway the 0.9.4 guard only CAPPED. The 3s FLL window aliases bursty
                                    * delivery → ±1000ppm noise the EMA walks → house_skew accumulates. A longer
                                    * measurement window (PTV_GENLOCK_WINDOW_MS) averages the bursts out → the
                                    * recovered rate ≈ the TRUE source rate → the house clock matches the source →
                                    * house_skew stays ~0 (accumulation stops at the source, not just capped).
                                    * Env-tunable WINDOW_MS + EMA_SHIFT, slew scales with the window; DEFAULTS = the
                                    * old 3s/shift-6 path → byte-identical until raised (sandbox A/B turns it on, then
                                    * promote). Guard (0.9.4) stays as the backstop. phase-2b (a true phase-lock that
                                    * drives house_skew→0 via a g_house_skew_us atomic) is the follow-up IF a residual
                                    * bias survives the long baseline. Validate via the EXTERNAL oracle / house_skew on
                                    * a multi-hour sandbox run. ---- 0.9.4 (genlock STABILITY guard, 2026-06-27): fixes the TruBLU A/V root
                                    * cause found via the 0.9.3 PROBE + cor-1 16h diag — NOT an audio drift but a
                                    * genlock RATE-RUNAWAY: jittery/bursty sources alias the 3s FLL window → noisy
                                    * sub-window rates that the loose ±1% gate folded in → a ±1000ppm slew-limited
                                    * limit cycle + unbounded house_skew runaway (8.6→28s/16h), which async masks
                                    * until it frays → visible desync after hours. Every internal A/V metric is BLIND
                                    * to it (proven: 28s skew under a flat err; the live wire moved +1647→+127ms
                                    * while wall/dts/span read ~+10ms) → the fix is the CLOCK, not the audio. Guard:
                                    * (A) hard absolute bound on the applied rate (PTV_GENLOCK_MAX_PPM, default 300)
                                    * + (B) relative outlier rejection of burst-aliased windows (PTV_GENLOCK_REJECT_PPM,
                                    * default 700, ≥2×MAX). Default-on, PTV_NO_GENLOCK_GUARD reverts; clean sources
                                    * (Cinestar ±45, AWE ±271 measured) sit inside both → unaffected. NOTE: this is a
                                    * SAFETY FLOOR — it caps the runaway SLOPE (~2→~1s/hr) but a biased source pinned at
                                    * the bound still accumulates house_skew; the full cure (longer-baseline/median rate
                                    * estimator that removes the burst aliasing) is the planned next iteration. The
                                    * PTV_AVTRIM audio
                                    * actuator is RETIRED (all 3 candidate signals proved blind); PROBE kept as the
                                    * diagnostic that exposed this. Validate via the EXTERNAL oracle on a multi-hour run.
                                    * ---- 0.9.3 (single-input A/V drift-null PTV_AVTRIM — PROBE, 2026-06-27): the slow
                                    * audio-late drift (root cause of TruBLU "fine at 3:00, broken at 4:30"; genlock
                                    * A/B-proven innocent) is invisible to the legacy patch-0007 closed-loop signal
                                    * here, because that signal needs video+audio on DIFFERENT clocks and ptvencoder's
                                    * house clock + AVLOCK put them on ONE (the Session-83 blindness 0007 escaped) —
                                    * the drift moved from the timestamp domain into the CONTENT domain. So this step
                                    * LOGS THREE candidate drift signals via [PTV-AVTRIM] (PTV_AVTRIM_PROBE) and the box
                                    * picks which tracks the wire oracle (Rule-0, don't assume): wall = wall_a(C)−wall_v(C)
                                    * production timing (vring now carries the video mux-handoff wall time); dts = the
                                    * legacy timestamp offset (expected flat = masked); span = async sample-vs-source-content
                                    * slip (content domain). PTV_AVTRIM reserved for the actuator (NOT built — built on the
                                    * validated signal at the resampler input, legacy-0007 control law). Single-input only;
                                    * both default OFF → byte-identical. Multiview (B4) is a separate later change.
                                    * ---- 0.9.2 (diagnostics/logging cleanup, 2026-06-27): the always-on -stats
                                    * progress line is now an OPERATOR-TRUSTWORTHY line — genlock state +srcppm
                                    * (promoted from PTV_DIAG) and a NEW `async` aresample-work rate (ppm). The
                                    * MISLEADING internal A/V estimates ([PTV-AVSYNC] offset/house_skew,
                                    * [PTV-SWRDELAY], [PTV-CHAIN] outA-V) drop behind PTV_DIAG. A `-log-legend` flag
                                    * (+ a compact legend at startup) documents every field. An egress emitted-PES
                                    * lip-sync `emitA-V` was built and REJECTED by wire-oracle validation (a +200ms
                                    * content shift moved the oracle +200ms but emitA-V 0ms — it tracks encoder
                                    * reorder, not the content↔PTS offset that is lip-sync), so lip-sync stays an
                                    * EXTERNAL measurement (drift-continuous.py). Logging-only; no timing path touched.
                                    * ---- 0.9.1 (genlock + shallow input prime, 2026-06-27): the single-input output
                                    * cadence (ALL rungs) is SLAVED to the recovered SOURCE frame rate. A sliding-window FLL in the
                                    * demux thread (per-~3s UNBIASED Σdc/Σdw of post-unwrap video DTS vs wall clock → EMA τ≈4-5min,
                                    * slew-clamped, wild-chunk reject; re-anchored across disturbance epochs but KEEPING the learned
                                    * rate) publishes a Q20 rate ratio, and each rung's pacer scales its per-tick wall span by it via a
                                    * phase accumulator (a rate change never teleports the target). This stops the house clock drifting
                                    * vs the channel (the eye-observed ~1s/30min output-slower drift), so house_skew→0 and aresample is
                                    * freed for honest A/V trim (the rate slave is single-input only; the multiview compositor clock is
                                    * unchanged). PTV_NO_GENLOCK reverts to byte-identical free-run. PAIRED with a SHALLOW input prime
                                    * (v0.9.1): the single-input frame_q cushion defaults to ~1s (g_preroll_ms=1000) — smooths the bursty
                                    * decode-rate dips while video+gate-hold stays UNDER the §7.5a gate's normal 3s cap (no cap scaling).
                                    * Multiview reverts to the compositor's hold.q (already a paced per-input de-jitter buffer). The deep
                                    * video_q prime + the gate-cap auto-scale stay available for an explicit deep PTV_PREROLL_MS (bursty
                                    * Fintech-class), dormant by default. (v0.9.0 defaulted a 2s deep prime for single+MV; it over-delayed
                                    * video → §7.5a force-release on TruBLU (dlvforced=11614) + grid startup-black; reverted after a 3-agent
                                    * review showed a paced whole-stream input buffer would feed back into the genlock estimator.)
                                    * See analysis/ptvencoder-avsync-genlock-design.md.
                                    * ---- prior 0.8.2 (gap-vs-splice fix, 2026-06-26): the discontinuity absorber no longer
                                    * "re-bases to continuous" a FORWARD jump on a dense AUDIO stream when it is an
                                    * audio-only SOURCE GAP — i.e. the VIDEO stream did NOT also forward-cross recently
                                    * (content signal: a real ad-splice jumps video too) AND this stream's packets were
                                    * genuinely wall-absent ~the jump. Such a gap is left un-absorbed so aresample=async
                                    * hard-pads silence and audio stays aligned with the house-clock-continuous video
                                    * (copied AC-3 keeps the real forward gap). Whole-program SPLICEs (video crosses) and
                                    * audio relabels with packets still flowing absorb exactly as before; BACKWARD jumps
                                    * unchanged (anti-stall). Fixes the AWE audio-dropout → permanent ~2.4s A/V step
                                    * (audio ahead) that internal PTS-domain metrics (lipsync=/dlvhold) could not see —
                                    * only the external source-vs-output oracle + [PTV-CHAIN] outA-V caught it.
                                    * PTV_NO_GAPDISCRIM=1 reverts; PTV_GAP_MIN_MS tunes the gap floor (default 700ms).
                                    * analysis/ptvencoder-avsync-gap-vs-splice-fix.md. ---- prior 0.8.1 (§13 hardening, review): startup-blackout budget 3x->2x preroll (worst-case ~16s not ~24s, documented); clamp deep_prime_packets to video_q-32 so the prime-wait is always satisfiable at high fps (>~68fps could exceed the queue cap ->永 time out); pre-h0 audio ring gated by g_aq_cap (256 default = byte-identical, PTV_AQ_PREROLL only when deep) so a slow-h0 NON-bursty channel stays bit-identical; documented the whole-session rung-0 lossless block + its decoder->video_q->demux->input back-pressure chain. No behavior change vs 0.8.0 on a deep-prime channel; default path now strictly byte-identical. ⚠ VALIDATION: the residual-rate-deficit failure mode drains the cushion over HOURS (8s cushion / 0.1% deficit ~= 2.2h) — a short box test FALSELY passes; soak Fintech >=3-4h to tell complete-fix (flat past ~3h) from stopgap (climbs again, envelope ~ cushion size -> needs clock recovery P3/B4).
                                    * 0.8.0 (§13 DEEP BURSTY-INPUT PRIME, opt-in per-channel): PTV_PREROLL_MS now sizes a deep startup cushion carried by video_q (not the ~1.6s frame_q cap) so HLS-segment bursty delivery (Fintech_247, Unique_TV: ~6s segment as a 1.3s burst + 4.7s gap) no longer starves the house clock into a monotonic house_skew runaway. Mechanism: the realtime-limited decoder delays its start until video_q banks ≥ PTV_PREROLL_MS worth of packets (demux fills it while waiting), and video_q is auto-sized to hold it (bounded). Cost: ~+PTV_PREROLL_MS latency on opted-in channels only. DEFAULT 350ms → 0 deep packets → BYTE-IDENTICAL (no decode delay; only bursty channels set PTV_PREROLL_MS≈segment+margin, e.g. 8000 for 6s segments, 12000 for 10s). Open risk: if a channel still climbs with a deep prime → true rate deficit (needs clock recovery, P3/B4), not a buffer.
                                    * 0.7.10 (§5.A.2 DEFAULT-ON): the shared-adj-at-own-crossing A/V-drift fix is now default ON (g_progoff_av=1) after live validation — TruBLU 13 ad-breaks eye-confirmed lip-synced (unwrap_inj flat, house_skew ≤33ms, no blowup) + Cinestar AC-3 channel 1h51m clean. PTV_NO_PROGOFF_AV=1 disables (A/B/rollback). With §5.A.1 directional threshold = the legacy-0004 single-input A/V-drift restore, complete.
                                    * 0.7.9 (§5.A.2 FIX — v0.7.8 had a live straddle blowup): dense V/A absorb the SHARED first-crosser discontinuity amount, but each still self-rebases its OWN wrap_off AT ITS OWN crossing (proven path) → no premature offset on un-crossed packets → no house_skew/aresample blowup. v0.7.8 applied prog_off to ALL packets immediately → during the V/A straddle the not-yet-crossed stream got the offset → house_skew blew up ~1372s on TruBLU live (audio destroyed). This version touches ONLY the rebase amount (shared vs own); apply path unchanged. Still zeroes V/A divergence. DEFAULT OFF; PTV_PROGOFF_AV=1, PTV_PROGOFF_DEBOUNCE_MS tunes.
                                    * 0.7.8 (§5.A.2, WITHDRAWN — straddle blowup): dense V/A shared prog_off applied to all packets; broke live. Superseded by 0.7.9.
                                    * 0.7.7 (§5.A.1 A/V-drift fix): DIRECTIONAL discontinuity-absorber threshold — FORWARD jumps default 1000ms (was 80ms), BACKWARD keep 80ms. Box-confirmed (TruBLU): the +90ms forward video-only frame-drops were being absorbed → video timeline compressed ~57ms each → audio behind ~+150ms/hr; at forward-1000 they flow through (player holds last frame, A/V aligned). Backward stays 80ms so a backward jump still absorbs → no aresample stall (v0.6.23). Knobs PTV_DISCONT_MS (forward) / PTV_DISCONT_BACK_MS (backward).
                                    * 0.7.6 (diagnostic, logging-only/byte-identical): [PTV-CHAIN] adds rawA-V (PRE-demux_unwrap source-native A/V) + unwrap_inj (= srcA-V − rawA-V) → separates source-inherent A/V drift (rawA-V grows) from demux_unwrap per-stream rebase divergence (unwrap_inj grows). The number that decides §5.A (program rebase) vs §5.B (genlock).
                                    * 0.7.5 (diagnostic): [PTV-CHAIN] traces source-content time (us) at the demux + at output emission for video/primary-audio every 10s — srcAV (input) vs outAV (output) localizes WHERE the A/V relationship diverges (source drift vs ptvencoder restamp). Logging-only/byte-identical.
                                    * 0.7.4 (diagnostic, logging-only/byte-identical): [PTV-SWRDELAY] logs the -af aresample filter's internal swr_get_delay() on the -stats cadence — the FAITHFUL resampler-slip sensor the PTS-based offset=/house_skew/sync_check-D are structurally blind to; min_hard_comp (set in ptvencoder.sh) should bound it.
                                    * 0.7.3 (P2 box-tuning from cor-1 A16 real-HW validation): (1) DELIVERY CAP default
 * 2s→3s — the real production-load hold is ~2s (TruBLU cor-1 dlvhold=2055ms; A0's 845ms underestimated), so the 2s
 * default cap-saturated (dlvforced climbing); 3s lets the precise DTS-match win (box-confirmed dlvforced 38033→0,
 * wire D −0.078→−0.057s), harmless on low-hold channels. (2) DROP-UNTIL-KEYFRAME now arms only on a LARGE jump
 * (PTV_DUKF_MIN_MS=1000) not the 80ms absorber threshold — a +90ms VIDEO-ONLY jitter blip on TruBLU spuriously
 * dropped a GOP; real splices were ≥120s so ≥1s cleanly separates them. Validated real-HW: TruBLU rode 4 real
 * ad-break jumps (+630/−120/−1461/−750s) audio-continuous no-stall (app-confirmed); AWE_Plus SCTE ad break
 * CDN-detected (clean splice). Spec: analysis/ptvencoder-p2-discontinuity-normalizer.md.
 *
 * 0.7.2 (A/V-sync redesign P2, stage 2b part 1 — DROP-UNTIL-KEYFRAME): after a detected
 * source discontinuity (ad-splice), the new timeline starts mid-GOP, so its pre-IDR P/B frames decode as a corruption
 * burst (greyed/torn) that the house clock then samples. Now drop video packets until the next IDR (AV_PKT_FLAG_KEY) in
 * demux_thread → the house clock dup-holds the last good frame across the splice = a CLEAN CUT instead of a burst.
 * Bounded by a wall-clock ESCAPE (PTV_DUKF_ESCAPE_MS, default 5s) so a no-IDR stream can't freeze the cell (the
 * session-109 28h-freeze lesson), armed FIRST-ARM-ONLY (never re-stamp the escape while armed — the re-arm slide).
 * Default ON; PTV_NO_DUKF=1 reverts. Mechanism local-validated (arms on disc / resumes at IDR / never arms on clean);
 * the real mid-GOP burst-suppression is a box property (the injected-concat boundary is keyframe-aligned). REMAINING
 * 2b: buffer-classify-keep-NEW (the interleaved-straddle whipsaw fix) — deferred pending box measurement of the
 * residual straddle glitch after 2a+dukf. Spec: analysis/ptvencoder-p2-discontinuity-normalizer.md §3.5.
 *
 * 0.7.1 (A/V-sync redesign P2, stage 2a — hybrid sparse program-offset): an ad-break
 * PTS jump used to ORPHAN the sparse copied streams (DVB-sub/teletext, data, SCTE-35) — they skip the per-stream
 * discontinuity absorber (their multi-second gaps would false-trigger it), so they got NO discontinuity offset →
 * desync by the jump, and on a BACKWARD jump (TruBlu −500s) their rebased ts<h0 → demux_pass dropped them → subs/SCTE
 * VANISHED for minutes. FIX (hybrid): track a program-level offset `prog_off` from the DENSE video reference's
 * discontinuity (the same −(delta−nominal) the video absorber applies to itself) and add it to the SPARSE streams in
 * demux_unwrap's apply step — a uniform constant shift (preserves their sparse inter-packet deltas, so NOT the v0.6.14
 * collapse) that moves them WITH the video across the splice. Dense V/A (incl. copied AC-3) keep their validated
 * per-stream self-rebase UNTOUCHED (applying prog_off to them too would double-count). SCTE-35 also rides prog_off in
 * its `pts_adjustment` rebase (0002) so the on-wire splice marker lands at the right content PTS after a jump. STAGE 2a
 * = clean-splice fix ONLY: prog_off mirrors the video absorber so it whipsaws on an INTERLEAVED straddle (trailing-OLD
 * after the first NEW pkt), and the copied-AC-3 whipsaw is untouched — both need 2b's buffer-classify (drops trailing-
 * OLD) + drop-until-keyframe. Default ON; PTV_NO_PROG_OFF=1 reverts sparse to v0.6.23 (A/B vs the whole g_discont
 * absorber). Spec: analysis/ptvencoder-p2-discontinuity-normalizer.md. Validation (gate B-copy) gated on the P1 soak.
 *
 * 0.7.0 (A/V-sync redesign P1): §7.5a POST-ENCODE DELIVERY-ALIGNMENT GATE — the
 * fftools "sync queue" the greenfield mux dropped. NVENC holds video ~0.85–0.9s (B-frames + CBR bufsize + GPU; A0
 * measured fleet-wide, encoder-caused) while transcoded audio + copied AC-3/MP2 are near-zero-latency → audio reaches
 * the muxer ~1s AHEAD of the video for the SAME content → audio-ahead-of-video on the wire → the downstream sync_check
 * (video_last − audio_last) trips → restart. The per-rung DlvGate HOLDS the dense near-zero-latency streams (transcoded
 * audio + copied AC-3/MP2) until that rung's VIDEO encode_push has emitted a DTS ≥ the held packet's DTS, then releases
 * in lockstep — A/V aligned on the wire. PTS are NEVER modified (only WHEN a packet reaches the muxer). Sparse
 * SCTE-35/subs BYPASS (their wire-arrival lead is a feature). One drainer (the rung's video output thread), many
 * enqueuers (audio threads block = back-pressure; the shared demux/copy thread drops-on-full so it never stalls the
 * input). cap_us force-release (default 2s) degrades to "audio ahead" rather than stalling on a blocked encoder; a total
 * video stall back-pressures audio (stays locked) + the watchdog owns the hang. Default ON for LIVE single-input;
 * PTV_NO_DELIVERY reverts to byte-identical-to-0.6.23 (audio direct); PTV_DELIVERY_MV gates multiview (default OFF in P1,
 * reworked in P3); PTV_DELIVERY_CAP_MS / PTV_DELIVERY_MAXQ tune. Offline (file out) always bypasses → byte-identical.
 * Stats: dlvhold=<max-hold>ms dlvforced=<cap-releases>. Spec: analysis/ptvencoder-avsync-redesign-spec.md §7.5a + App B.
 *
 * 0.6.23: FIX multiview per-slot AUDIO STALL on a leg's source PTS DISCONTINUITY (task#23, TruBlue 2x2 cor-2: "mva a0 sound not playing" → then "whole multiview not playing"). ROOT CAUSE (reproduced + measured locally from a faithful read-only tsp capture of all 4 TruBlue legs, test-scripts/repro/trublu-disc-repro.sh + PTV_DBG_VDTS frame-in/enc-out/mux-in trace): TruBlue's ad-splice drops the program DTS BACKWARD hundreds of seconds (e.g. 523.9s→10s = −513.9s, NOT a 33-bit wrap since |Δ|<half). The composite VIDEO survives (the compositor re-stamps output to the house clock, rung_pts → immune to ANY source jump), but the source-content-anchored TRANSCODED AUDIO does not: aresample=async needs a monotonic input, so the backward leap made that slot's audio drain STALL (in0/a0 emitted 64 packets ≈1.3s then went silent for the whole run while video + the other 3 audios ran full-length). The stalled a0 then degrades/freezes the mux interleaver = the whole-grid outage. ⚠ The incident's earlier "composite VIDEO DTS corrupted by the mpegts MUXER" attribution was WRONG: the `[mpegts] Packet corrupt / DTS out of order / Invalid timestamps stream=0` lines are INPUT DEMUXER warnings (demux.c:589/1006/1468 — the [mpegts] ctx is the in0 INPUT demuxer), benign (the corrupt splice packet is dropped); the composite video reaching the muxer is provably clean (rung_pts, monotonic, verified at frame-in/enc-out/mux-in). FIX: demux_unwrap's discontinuity absorber (v0.6.0, which re-bases a >g_discont_ms forward jump to last+nominal for continuous V/A streams) now also absorbs BACKWARD jumps (delta < -thresh, still NOT a full wrap which delta<-half catches) — the same re-base formula (wrap_off -= delta-nominal) maps the new ts to last+nominal for either sign. So the audio resampler, the compositor h0/skew math (also kills a catastrophic lag=513880ms blowup), and any copy stream all stay on one continuous monotonic timeline across an ad-splice. demux_unwrap is per-source-packet (runs once, before the video/audio split + copy fan-out) so the fix covers every consumer. VALIDATED local (Rule 0, symptom moved): trublu fast (backward disc) a0 64→1821 pkts continuous; trublu full 8min real-timing (in2 wrap @24s + in0 forward disc @7.5min + backward jumps) all audio continuous @1.00x; clean grid4 0 spurious absorbs; single-input byte-identical (0 absorbs; the path I changed never executes on a clean source — proven by a stashed-binary A/B); copy-AC3 mv 0 backward DTS / 0 EINVAL. SUBTITLE/DATA still skip the absorber (sparse, v0.6.14); the 33-bit wrap branches unchanged. ptvencoder.c-only → folds into v2 patch 0001. 0.6.22: NOISE-ADAPTIVE acquire threshold — eliminate the residual ~4/min micro-acquires that v0.6.21's 12s refractory bounded but didn't zero on very-jittery-source legs (box: GBNews/Curiosity/PureFlix/REVn carry vlag ±300–560ms source-PTS jitter; the fixed 40ms threshold sits below their offset noise floor → an acquire every refractory window forever). FIX: track each leg's offset jitter (pll_dev = slow EMA, shift 9 τ≈11s, of |off−pll_ema|, seeded 0) and set the effective acquire threshold thr = max(g_pll_acquire_us, g_pll_noise_k·pll_dev) capped 1.5s. dev≈0 at startup → thr=40ms → the big DC bank acquires immediately; then dev ramps to the leg's noise → thr rises above it (e.g. ~450ms for ±150ms jitter) → steady-state noise can't re-fire. Clean legs (dev≈0) keep the exact 40ms tightness (RAV/dead-band win preserved). Knobs PTV_PLL_{NOISE_K=3 (0 disables),DEV_SHIFT=9}; [PTV-AVSYNC] pll[…] gains dev=Nms (per-leg noise, visible without PTV_DIAG). Local A/B (PTV_PLL_TESTNOISE_MS): pure ±150ms noise → acquires collapse to ~startup-only then 0 (vs 0.6.21's 4/45s); induced 533ms bank still acquires once → offset 0. MULTIVIEW-PLL only; clean/single/copy untouched. 0.6.21: FIX the PLL acquire SELF-EXCITED LIMIT CYCLE on jittery NTSC legs (v0.6.20 fleet rollout regression — TruBlue/PureFlix grids "didn't play"; the video pipeline was PROVABLY CLEAN dup=0/qdrop=0/1.00x, so it was an audio-loop fault). ROOT (proven by box PTV_DIAG + a PTV_NO_AVSYNC_PLL A/B): on legs whose measured offset carries ±100–200ms noise, the v0.6.19 40ms threshold tripped the acquire ~every 7s, ALTERNATING drop↔pad (acq=92–167, ~9s drop + ~9s pad), because each acquire's own drop/pad perturbs the next vring measurement → re-triggers = a limit cycle. The A/B nailed it: with the PLL OFF the same leg's offset jitter was only ±35ms (vs ±165ms with it on → self-excited ~5×), AND the slots had REAL frozen startup banks (a0 −1334ms, a1 −967ms audio-late) that open-loop B1 leaves uncorrected → the acquire is NEEDED, it just must not chase the residual. FIX (damp, keep the acquire): (1) HARD refractory g_pll_refractory_us=12s after any acquire (was conflated with g_pll_acquire_n ≈0.68s — far shorter than the ~7s thrash period) → bounds acquires to ≤1/12s regardless of noise spectrum; (2) slower offset EMA shift 5→7 (τ≈2.7s) → averages the zero-mean ±150ms noise below the 40ms threshold so only the DC bank triggers. Net: snaps a real startup bank ONCE, then leaves the ±35ms residual to the glitch-free TRACK. MULTIVIEW-PLL only; PTV_PLL_{REFRACTORY_MS,EMA_SHIFT} override; PTV_PLL_TESTNOISE_MS injects a ±N square wave to reproduce the limit cycle locally (local sources are clean). Bigger INPUT buffer RULED OUT: not bursty starvation (no dup/drop/adrop/skew-runaway); the banks are async startup over-production and the jitter is a control-loop instability. 0.6.20: FLIP the B3 closed-loop A/V PLL to DEFAULT-ON (g_avsync_pll 0→1) after the v0.6.19 box A/B PASSED on BOTH boxes: cor-2 RAV 2x2 (banked tmtg) all 4 slots converged within ±17ms (a1's frozen bank acquired drop 533ms→offset +0), `lipsync==−offset` faithful, 1–2 acquires/slot no thrash, 1.00x, 0 backward/EINVAL; live-transcoder grids (clean multiview, hours) NO-REGRESSION — offset ±3ms, TRACK glitch-free follows small vlag drift, acq≈1 over hours, 1.00x, 0 errors. Revert env added: PTV_NO_AVSYNC_PLL=1 → open-loop B1 follow (the env parse had NO disable path before; PTV_AVSYNC_PLL=1 stays an implicit no-op = the new default). MULTIVIEW transcoded audio ONLY; single-input + copy/sparse (DVB-sub/SCTE-35/copied-AC-3) BYTE-IDENTICAL regardless of the flag. The always-on [PTV-AVSYNC] health line (lipsync/offset/vlag/alag) is gated on -stats, NOT PTV_DIAG, so operators see the faithful A/V number on the -stats_period cadence without any diag env; only the verbose [PTV-PLL]/[PTV-DIAG] lines need PTV_DIAG. ⚠ point any A/V-health monitoring (sync_check.sh) at the `offset=` field. 0.6.19: (1) FIX the always-on [PTV-AVSYNC] `lipsync=` headline for the B3 PLL path — it was the async_pad span estimate (outspan−content−lag_true), which does NOT account for the PLL's content drop/pad retiming (af_applied_us), so on a CONVERGED slot it kept reporting the bank the acquire had already removed (lipsync ≈ applied → e.g. RAV box read lipsync −258/−812/−1665/−504ms while the faithful vring-paired `offset` was −8/−85/+3/+4ms and the eye was clean). Operators (and any monitoring/sync-check parsing the field) read "off" on a synced channel. FIX: headline the FAITHFUL measured offset (−av_offset_us; sign: offset<0 = audio late ≡ lipsync>0 = audio late) whenever the vring has paired, fall back to the span estimate only before it pairs (offset=--). Logging-only, BYTE-IDENTICAL. (2) TIGHTEN the PLL dead band: lower g_pll_acquire_us 100→40ms so a STABLE sub-100ms residual gets snapped in by a whole-frame acquire instead of stranded (TRACK is guard-limited on jittery NTSC sources → can't trim it; box a1 sat at −84ms: 84<100 threshold so acquire refused, TRACK too weak). The flatness debounce (threshold/4 = 10ms) still rejects jitter so converged (|ema|<40) and wandering slots don't churn. Plus acquire quantization now rounds to the NEAREST whole frame (was truncate-toward-0) → residual ≤½ frame (~11ms) not ≤1 frame; a1's −84ms → one acquire → ~−1ms (well inside the ±25ms gate). MULTIVIEW-PLL only; PTV_PLL_ACQUIRE_MS overrides. 0.6.18: B3 PLL fix — acquire on ANY stable large offset (drop the startup-window/disturbance-event gate). tmtg RAV box A/B of 0.6.17 (PTV_DIAG): the three FAST-forming banks acquired in the first ~3s and converged (offset −32/−42/−89ms), but a slot's SLOW-forming +1.1s bank stabilized AFTER the 5s startup window with no disturbance epoch → the gate refused to acquire it → stuck at −1100ms. ROOT: big banks accumulate slower than the 5s window; the startup/event gate (v0.6.17 N4) is too restrictive. FIX: `may_acq` drops the `((in_startup && acq<k) || armed)` clause — fire whenever |pll_ema|>threshold AND stable (the stability-debounce already rejects noise; the refractory throttles; converged slots' sub-threshold residuals won't re-fire). A frozen bank now converges in 1–2 refractory-throttled acquires regardless of when it forms. The startup-window/disturbance-epoch machinery (g_pll_startup_us, g_pll_acquire_k, the atomic per-input epoch + its compositor/demux writers) is now DORMANT (left in place, harmless). KNOWN residual (deferred): the ~30–90ms post-acquire residual on the fast slots is TRACK-limited — the monotonic guard fires on most frames of these jittery NTSC sources so the conditional-integration anti-windup skips the integral; acquire (content drop) is the reliable lever, TRACK (PTS nudge) has weak authority here. 0.6.17: A/V PLL redesign Phase B3 — CLOSED-LOOP two-regime A/V controller for MULTIVIEW transcoded audio (PTV_AVSYNC_PLL, default OFF for box A/B). ROOT (measured fleet-wide on tmtg-cor-transcoder-2 via the always-on [PTV-AVSYNC] vlag/alag split): every multiview slot banks a CONSTANT per-slot audio-late offset at startup (alag a frozen +0..+2100ms STEP — GAFamily +0, PureFlix +499, RAV +2034, GBNews +2100 — NEVER drifting; vlag never drifts ⇒ audio-side, not a video regression). aresample=async over-produces over the startup gap and the v0.6.8 monotonic guard FREEZES it; the open-loop audio-follow steers applied→house_skew (the VIDEO's lag) and is structurally blind to the bank (applied=house_skew, trk≈0, yet offset −61..−2163ms). A pure legacy-style slow integral is the WRONG tool for a 2s STEP (210s to unwind at 10ms/s). FIX: close the loop on the faithful measured av_offset_us (=vlag−alag) with a two-regime controller, BOTH on the B1 content-anchored base (want=opts+applied) so the acquire's content-drop and applied step CANCEL in want (guard never sees a backward step): (1) ACQUIRE — one-shot drop(advance)/pad(delay) sized to the FROZEN bank, snaps it out in one tune-in skip; stability-debounced (large AND flat, so Δ sizes the frozen — not still-forming — bank), startup fires ≤k times then mid-run only on a disturbance epoch (atomic, bumped by slate-return in compositor_thread + discont absorber in demux_unwrap — two writers); bumpless EMA credit (pll_ema−=Δ) + refractory so it never re-fires/over-drops. (2) TRACK — type-1 integral trim (step=ema·frame/τ, rate-clamped to g_af_rate_us, no dead zone), conditional-integration anti-windup vs the guard; type-1 suffices since the disturbance is a STEP (no ramp ⇒ no r·τ residual). Drives offset→0; gate is the EMA-SMOOTHED offset (instantaneous = vlag jitter, which the loop rides at the mean, not chases). MULTIVIEW transcoded audio ONLY; single-input + copy paths BYTE-IDENTICAL/unchanged (flag-gated; copy stays on the ≥0 floor + monotonic clamp). Knobs: PTV_PLL_{EMA_SHIFT,TAU_MS,ACQUIRE_MS,ACQUIRE_N,STARTUP_MS,ACQUIRE_K}. [PTV-AVSYNC] gains a pll[ema/applied/acq/guard/drop/pad] view; [PTV-PLL] logs each acquire (PTV_DIAG). 0.6.16: the always-on [PTV-AVSYNC] line now leads with `lipsync=±Nms` — the faithful pipeline-introduced lip-sync error (audio's realized output-vs-content lag async_pad − video's TRUE lag lag_true; + = audio late), i.e. the PTV_DIAG [PTV-LIPSYNC] `err` folded into the no-flag stats line (operator's headline A/V number). `offset` (vring-paired) stays as the independent cross-check (lipsync>0 ≈ offset<0). The old multiview actuator-residual field `err=` is renamed `trk=` to avoid two "err"s. Logging-only, byte-identical. 0.6.15: FIX — multiview per-slot audio banked 0.3–2.5s LATE at startup (tmtg-cor-transcoder-2; "sound completely off"). ROOT (reproduced local from real tmtg RAV captures via tsp UDP, traced with PTV_ATRACE): h0 was anchored in the DECODE thread to the first DECODED frame, but under a deep startup jitter-buffer prime the compositor's first DISPLAYED frame is a different/later content → the displayed video leaps ~prime-depth AHEAD of h0 at tick 0 → P2 (v0.6.3 h0 re-anchor) shoves h0 forward → the transcoded audio's opts steps backward → the v0.6.8 monotonic guard advances out_a and FREEZES a permanent +Δ bank; a COPIED audio track's DTS would jump backward into the clamp (freeze; historically the EINVAL no-data outage — d2460f4180/v0.2.3, 9b1f3843f9/v0.2.1). FIX: anchor each slot's h0 at the COMPOSITOR'S FIRST DISPLAY (h0 = disp_src − tick·tick_dur) so sk=0 from the start and P2 never fires — audio + copied tracks anchor to the SAME h0, nothing banks or clamps. MULTIVIEW ONLY; single-input keeps the decode-thread anchor (BYTE-IDENTICAL). PTV_NO_H0_AT_DISPLAY=1 reverts (A/B). Doesn't touch buffer depth/cushion/latency (B2 "deep prime helps" intact) — distinct from the v0.5.9 per-frame display clamp that stuttered. Verified local: tmtg4 alag→0 all slots, copied AC-3 monotonic (no clamp), grid4 + single-input + single-input-AC-3-copy unchanged. PTV_ATRACE = temp per-audio-frame B1 trace (default off, byte-identical). 0.6.14: FIX — copied SPARSE streams (DVB subtitles, SCTE-35 data) were thrown OUT OF SYNC by the v0.6.0 discontinuity-absorber. demux_unwrap's forward-DTS-jump absorber (g_discont, re-base a >PTV_DISCONT_MS=80ms jump to last+nominal) ran on EVERY stream. Continuous video/audio are ~1 frame apart so only a real glitch trips it — correct. But sparse subtitle/data streams have NATURAL multi-second inter-packet gaps (DVB-sub events seconds apart, SCTE-35 ad markers minutes apart), so essentially EVERY packet's gap exceeds 80ms and got "absorbed" → the sparse timeline COLLAPSED (subtitle inter-packet deltas crushed to the 20ms nominal, whole stream shifted) → subs drift out of sync / never paint; ad-marker positions would shift too. ROOT-CAUSED by A/B on cinestar_src_5min.ts (4 DVB subs): default ON crushed deltas to 0.02s; PTV_NO_DISCONT=1 preserved the source deltas exactly. FIX: gate the forward-jump absorber to ct==VIDEO||ct==AUDIO; SUBTITLE/DATA skip it. The 33-bit WRAP branches (delta<-half / >half) STILL apply to every stream (copied AC-3/SCTE-35 across the 2^33 roll — the v0.2.1 reason). Verified: default-ON output now reproduces source subtitle deltas bit-for-bit, video/audio discont-absorb unchanged. 0.6.13: FIX — CLI -metadata:s:s:N / -disposition:s:N on COPY streams (subtitles, extra-audio, data) was IGNORED. The transcoded-audio path applied per-stream CLI metadata/disposition (apply_stream_meta, type 'a'), but the copy/passthrough loop only carried the SOURCE language+disposition and never called apply_stream_meta → -metadata:s:s:N language=/title= and -disposition:s:N silently did nothing (multiview operators could name audio views but not subtitle views). FIX: the copy loop now calls apply_stream_meta(tlet, tidx) per copy stream, with the type letter from the source codec_type (a/s/v/d) and a per-type output index seeded past the transcoded streams (1 composite video + n_audio transcoded audio; subs/data start at 0), incremented in stream-creation order = FFmpeg's -metadata:s:<t>:N numbering. So copied subtitles now honor -metadata:s:s:N (title/language override) + -disposition:s:N, exactly like audio. Source language/disposition stays the default when no CLI override is given. 0.6.12: A/V-SYNC STATUS in STATS (always-on, single-input incl., §8). The MEASURED A/V offset (offset=vlag−alag, − = picture ahead of audio) is now computed on EVERY channel (the [PTV-AVSYNC2] video-output ring + the audio-drain pairing are no longer gated by PTV_AVSYNC_PROBE — they were proven negligible-cost on the box, "probe on ALL channels", speed=1.00x) and printed on the -stats_period cadence at AV_LOG_INFO via the [PTV-AVSYNC] line, so operators running `-stats_period 10` at info level SEE the real lip-sync number live without any env flag. The line now prints for SINGLE-INPUT too (was multiview-only): single-input shows offset + vlag/alag + house_skew (its house-clock lock state); multiview additionally shows the per-slot actuator state (applied/err/nudge/acq). offset=-- until the first audio frame pairs against the video ring. The verbose [PTV-AVSYNC2] decomposition (vlag/alag base/dev + ring + pairδ) stays opt-in behind PTV_AVSYNC_PROBE for deep diagnosis. Fulfills the plan §8 commitment ("the [PTV-AVSYNC] status line gains the measured offset ... single-input included"). Output BYTE-IDENTICAL (logging-only). 0.6.11: built-in discardcorrupt now covers ALL streams (was video-only) so dropping the CLI -fflags +discardcorrupt is a zero-regression swap — and unlike the CLI flag (which makes libavformat discard SILENTLY inside av_read_frame, hiding the count), the built-in COUNTS video corrupt drops in the `corrupt=` stat. RECOMMENDATION: remove -fflags +discardcorrupt from the command line and rely on the built-in (default ON; PTV_KEEP_CORRUPT=1 reverts). 0.6.10: FRAME-LOSS in STATS + -fflags +discardcorrupt. Surface the two frame-loss sources that cause the multiview leap, on the -stats_period cadence (so operators SEE it): per-input qdrop (video_q overflow = vdrop) + corrupt (demux AV_PKT_FLAG_CORRUPT discards + decode AV_FRAME_FLAG_CORRUPT drops). Multiview: appended per-input to the compositor stats line (" in0:qdrop=N/corrupt=M …"); single-input: "qdrop=N corrupt=M" on the progress line. Plus g_discardcorrupt (default ON, = -fflags +discardcorrupt): the demux now COUNTS and DROPS corrupt video packets before decode (DemuxArgs.vcorrupt) — a corrupt frame, like a dropped one, becomes a content gap the position-anchored composite leaps across; discarding early + counting makes it observable. PTV_KEEP_CORRUPT=1 keeps them (prior behavior). 0.6.9: Phase B #1 — deeper video_q (48→256) to STOP startup frame loss = the multiview leap ROOT. Box (multicast, realtime source) dropped ~30 video frames in the first ~1s (vdrop spiked then went flat; holddrop=0; [PTV-DISCONT] NEVER on the video stream → NOT a PTS discontinuity, the absorber can't help) because the decoder's init window produces nothing while the realtime source fills the 48-deep video_q → overflow drop → a content GAP → the position-anchored composite video LEAPS to the newest content → audio left behind = ~600ms-1s per-slot PICTURE-AHEAD (the P2/REANCHOR2 + audio-late residual all trace to this). Single-input is immune: content-anchored video turns a dropped frame into a harmless output PTS gap (A/V stay aligned) — which is ALSO why the legacy single-input PLL never saw this. FIX: video_q 48→256 absorbs the one-time decoder-init backlog (decoder then drains it faster than realtime and catches up; steady-state near-empty); drop-newest stays the backstop for sustained overload. PTV_VIDEOQ overrides. Validate on the relay: vdrop→0, no content leap, [PTV-AVSYNC2] offset stays ~0 (no P2 storm, no audio-late). 0.6.8: B1 MONOTONIC GUARD (fix box stall). B1 set multiview audio out = opts + offset, where opts (async/buffersink output pts) STEPS BACKWARD when h0 is re-anchored forward (P2: opts = buffersink − h0_samp, larger h0 → smaller opts) or at a source PTS discontinuity (box live feeds throw +hundreds-of-ms jumps). The pre-B1 free counter was monotonic BY CONSTRUCTION; content-anchoring lost that → backward out_a → libfdk_aac "Queue input is backward in time" + mpegts "non monotonically increasing dts" → that audio stream stalled and the mux interleaver WEDGED (muxed frozen, frame_q full → grids sent NO data; box-observed at startup, ~−785ms backward step). FIX: keep out_a monotonic + frame-spaced (af_last_out guard); on a backward step it advances at nb (dense, like the old counter) until opts recovers. Local missed it (built-in aac not libfdk_aac; file not UDP; P2 non-deterministic). 0.6.7: A/V PLL redesign Phase B (B2) — track vlag faster. B1's content-anchored offset tracked the per-slot lag at only 2 ms/s, so a slot whose source is momentarily slow at startup (its cell dups → vlag ramps ~6–8 ms/s and settles at e.g. +200 ms) had the audio converge over ~100 s (≤~140 ms audio-ahead meanwhile). REVISED ADR: this residual is SOURCE-SLOWNESS dups, NOT the deep prime — and post-B1 a deep prime HELPS (its cushion absorbs slowness, keeping vlag=0 longer; a shallow prime underruns sooner). So "bound the prime" was backwards. FIX (B2): raise the follow-rate ceiling g_af_rate_us 2→10 ms/s so the smooth content-anchored offset tracks the dup ramp in near-real-time; 10 ms/s ≈ 1% (under the ~2% audible budget), engaged only transiently during convergence (steady-state step=gap is tiny). PTV_AF_RATE_MS_S overrides. 0.6.6: A/V PLL redesign Phase B (B1) — CONTENT-ANCHORED multiview audio. Phase A's [PTV-AVSYNC2] probe localized the per-slot desync to the AUDIO side: the multiview audio-follow emitted on a FREE-RUNNING sample counter (af_next_pts) that banked aresample=async's STARTUP over-production into a permanent audio-late offset (alag +400..+1252ms, the dominant term; vlag≈0). Single-input was immune because content-anchored (out=opts, async's self-correcting target). FIX (B1): multiview audio now also CONTENT-ANCHORS — out = opts + a smooth rate-limited offset (≤PTV_AF_RATE_MS_S) that tracks the compositor's per-slot lag (house_skew) so audio follows the video DISPLAY, seeded to the current lag at the first frame (no glitch). No free counter, no drop/pad/silence/acquire. Makes alag→house_skew=vlag ⇒ measured offset→0. Converges multiview audio onto the single-input mechanism (unification down-payment). MULTIVIEW ONLY; PTV_AF_NO_ANCHOR=1 reverts to the pre-B1 free-counter path (A/B); single-input BYTE-IDENTICAL. Validate via [PTV-AVSYNC2] on the SRT relay: offset→~0 on the deep-prime slots, clean slots unchanged. (B2 = bound the deep video prime; B3 = thin closed-loop trim on the measured offset — to come.) 0.6.5: A/V PLL redesign Phase A — READ-ONLY measurement probe [PTV-AVSYNC2] (PTV_AVSYNC_PROBE=1; analysis/ptvencoder-avsync-pll-redesign-plan.md). Measures the REAL per-track lip-sync offset out_v(C)−out_a(C) by pairing each emitted audio frame's source content C against the output time the VIDEO showed that SAME content (a per-input ring of (displayed abs-src → out_v), written by the compositor in multiview / the master output thread in single-input). Reports offset + the video_lag/audio_lag split (§3.2a: which side moved, with slow EMA baselines + deviation) + the content pairing residual (§3.2b). Faithful where the old proxies (async_pad/house_skew/lip-sync err) were confounded for the audio-follow path, because out_a is the ACTUAL emitted pts (af counter+nudge in multiview, opts in single-input). NO actuator — measures only; gated PTV_AVSYNC_PROBE, prints on the -stats_period cadence. Single-input subtracts house_skew from the audio content key (single-input injects it at the graph input). M-b cross-check = "offset ≈ 0 on a clean synced source" (local clean run), not separate code. Purpose: validate the measurement against the box eye (mvb ~1s, Fé drift) BEFORE building the closed-loop controller (Phase B). Zero behavior change when off; BYTE-IDENTICAL output. 0.6.4: multiview audio-follow ACTUATOR upgrade (P1) — glitch-free smooth tracking. The v0.6.2/0.6.3 audio-follow corrected the per-slot lag only with whole-frame drop/pad on a 40ms threshold → it tracked the slow per-slot drift (source-vs-house clock, measured +360ms/35min on a live slot) in discrete ~40ms hops (box symptom: "A/V sometimes off then OK again") and left a ±frame residual ("audio slightly behind" on re-anchored slots). FIX: two-mode per-slot controller in audio_drain_fg — keep the fast discrete drop/pad ONLY to ACQUIRE a large gap (>PTV_AF_ACQUIRE_MS, default 100; startup ramp / big jump the smooth rate can't catch), and otherwise TRACK the residual+drift with a SMOOTH rate-limited (≤PTV_AF_RATE_MS_S, default 2ms/s — imperceptible) sub-sample PTS nudge (af_nudge_us added to the continuous output counter; no silence inserts, no content drops, monotonic since rate≪frame). Reuses the legacy 0007 PLL's rate-limited actuator idea, per slot, driven by the directly-measured lag (NO jump_comp). MULTIVIEW ONLY; PTV_AF_NO_PLL reverts to pure discrete; single-input BYTE-IDENTICAL. Verified local SRT relay (2x1+4-up): zero discrete hops after startup (smooth nudge tracks the drift), transcode↔copy xcorr +48ms→+21ms (q=0.994), 0 clamp, all healthy. Also adds the always-on [PTV-AVSYNC] per-slot status line on the -stats_period cadence (obeys -nostats, NOT gated by PTV_DIAG): lag (cell's measured video-vs-house offset) / applied (audio retiming in effect) / err (lag−applied residual, ~0=tracking) / nudge / cumulative acquire work. 0.6.3: multiview per-slot h0 RE-ANCHOR — floor each slot's lag to ≥0 so a cell is never displayed AHEAD of the house clock, which (a) is physically wrong for a frame-synchronizer and (b) is UNCORRECTABLE on a COPIED audio track (a copy can only be delayed, not advanced — a backward DTS hits the monotonic clamp). ROOT (P0, local SRT relay): a slot's video leaps far ahead (−560ms on a 2x1, up to −2.5s on a 4-up) from an anomalous first decoded frame and/or a deep startup buffer prime (the open-join barrier lets fast decoders over-fill their jitter buffer while waiting for the slowest input). FIX: when a slot's lag drops below −PTV_H0_REANCHOR_MS (default 120), re-anchor its h0 forward (h0 += deficit) so the lag lands at +1 tick (slot reads slightly BEHIND = the normal buffered state): video display unchanged, transcoded audio rides the same h0+house_skew (stays locked), copied audio now only needs to DELAY → correctable. MULTIVIEW ONLY (n>1); PTV_NO_H0_REANCHOR reverts; PTV_H0_REANCHOR_MS tunes. VERIFIED local SRT relay (real POP TV + HD History + the 4 Grid feeds): 4-up lag −2500ms→≥~0; transcode-path(drop/pad) vs copy-path(h0-rebase) of the SAME source agree to +48ms (xcorr q=0.987) ⇒ copy tracks video as well as the box-confirmed transcode; no muxer clamp storm; single-input BYTE-IDENTICAL. (PTV-LIPSYNC err is confounded for the audio-follow path on jumpy sources — the xcorr path-consistency check + box eye-check are the oracles.) 0.6.2: AUDIO-FOLLOW now CONTINUOUSLY RE-TRACKS (was one-shot). ROOT (box+local-SRT-relay confirmed via PTV-LIPSYNC trajectory): a slot's per-slot video lag RAMPS IN over ~30s (in1: 0→+320ms then rock-stable) but the one-time latch fired at t≈1s while lag was still ~0, latched 0, never re-tracked → that slot's audio left permanently ~the steady lag AHEAD of video (~1s on the box; mvb/HD-History symptom). FIX: compositor keeps a slow EMA (~1.3s, smooths ±100ms interlaced-PTS jitter) of each slot's measured lag and publishes it every tick instead of freezing one early value; the drain's existing >40ms-threshold deterministic drop/pad re-tracks it (lag>0 pad/delay, lag<0 drop/advance) through the startup ramp and any later drift, and stays put once settled (no churn). Multiview-only, gated n_input>1 && g_audio_follow; single-input BYTE-IDENTICAL. PTV_NO_AUDIO_FOLLOW reverts. 0.6.1: multiview per-slot A/V FIX = AUDIO-FOLLOW (Option A). ROOT (confirmed: single-input synced on the SAME live feed, multiview not): composite video is POSITION-anchored (rung_pts; one shared frame can't be content-stamped per cell) while audio is CONTENT-anchored (src−h0); at the join they sit on different origins → stable per-slot offset = "audio behind video". Single-input has no split (video=(src−h0)/tick, same h0 as audio) → untouched. FIX (multiview only, n_input>1): compositor latches each slot's STABLE signed offset (avg past the lossy join, re-latch on outage); the slot's audio applies it as a ONE-TIME deterministic correction — DROP content (advance) or PAD silence (delay) on a continuous gapless output counter — landing audio on the video's displayed-content clock. Deterministic because aresample=async is far too slow (~20ms/s) and can't advance. PTV_NO_AUDIO_FOLLOW reverts. 0.6.0 discont-absorber: default ON (helps copy/sparse streams); 0.5.9 clamp: DEFAULT OFF (stuttered; opt-in PTV_MV_CLAMP). 0.6.0: FIX multiview per-slot audio-late = per-input source PTS-DISCONTINUITY ABSORBER. ROOT CAUSE (live-repro confirmed via SRT relay of the real 1080i50 Grid feeds): the source throws a forward PTS jump of a few hundred ms to ~1s at the live join (in1 +480 / in3 +960) while FRAMES stay continuous (one per tick, buffer full, holddrop=0) — a timestamp glitch, NOT lost frames. Raw, it shifts that slot's content→output mapping so the cell video leaps ahead of its (continuous) audio = per-slot "audio behind video", stable for the whole run. FIX: demux_unwrap now also absorbs an arbitrary forward DTS jump (>PTV_DISCONT_MS, default 80) the same way it absorbs the 33-bit wrap — a per-stream offset re-basing to last+nominal, keeping video+audio+copy on one continuous timeline → lag→~0, video stays SMOOTH. The 0.5.9 content CLAMP is now DEFAULT OFF (it stuttered on jittery sources; opt-in via PTV_MV_CLAMP). PTV_NO_DISCONT reverts. 0.5.9: (superseded) house-clock content clamp. ROOT CAUSE (box+local confirmed): a startup/source PTS gap (skipped/corrupt frames during decode startup) makes a cell's video content leap AHEAD of the house clock (lag_true −480..−900ms, audio innocent); the compositor showed the jumped frame immediately → video raced ahead of its (continuous) audio → per-slot "audio behind video". FIX: compositor displays a frame only once the house clock reaches its content-time (disp−h0 <= out+1tick); an ahead-of-clock frame is held one tick at a time → the cell's video freezes across the lost-frame gap (correct for lost video) while audio continues → A/V stays locked, lag→~0. Compositor-only; audio path untouched. Validated locally vs the flash+beep ruler (startup-gap repro: slot +354ms→~baseline). PTV_NO_MV_CLAMP=1 reverts. 0.5.8: [PTV-START] per-tick startup trace (first ~3s, per slot: h0/srcpts/content-age/output/qd) to SEE how the per-slot video-lead onsets — box showed holddrop=0 (NOT jitter-buffer drops) yet video leads the house clock, so the cause is a startup PTS irregularity, not a buffer. 0.5.7: compositor mv line adds per-slot /holddrop= (per-input jitter-buffer drop-oldest count) to confirm the multiview audio-late ROOT CAUSE measured on the box: per-slot VIDEO leads the house clock by a fixed startup offset (lag_true −640/−800/−900ms, mvb 0; audio innocent: house_skew=0 async_pad=0). Hypothesis: early-decoding feeds overflow the 48-frame hold at startup → drop-oldest skips that cell's content ahead → displayed video leads. holddrop>0 on the leading slots at startup confirms it. 0.5.6: PTV-LIPSYNC diag — faithful per-slot pipeline-introduced lip-sync error err=async_pad−house_skew (REPLACES the misleading av_off, which was production-thread buffer lead, not playback sync: +3.5s offline / −0.2s live for identical IN-SYNC content). Compositor mv line adds per-slot /lag= (TRUE uncapped video lag) so 250ms-cap saturation is visible (lag>>skew = audio can't follow). Cross-validated locally vs the flash+beep ruler (grid4-sync.sh): healthy err≈0 == ruler in-sync. Gated PTV_DIAG. 0.5.5: FIX per-slot audio-late in multiview — audio arriving before a slot's video sets h0 was DROPPED, so the slot whose video is slowest to acquire its first frame lost the head of its audio (first_out up to ~1s = the per-slot "audio delayed"; box-confirmed on Grid_2x2). Now buffer pre-h0 audio (bounded ring) and replay it once h0 is known, keeping content>=h0 -> first_out~0 all slots. ADIAG probe retained to verify. 0.5.4-adiag (diag, temporary): PTV-ADIAG per-track audio-vs-video offset (av_off) + g_vout_us — MP2 tracks land ~1s audio-late from aresample=async startup over-production (first_out~16ms aligned; av_off ~+1s for high source-V-A MP2 inputs). Gated PTV_DIAG; remove after fix. 0.5.3: code-review fixes — og_spec buffers sized for "disposition" (was silently truncating -disposition/-disposition:a); -an now honored (suppresses auto-selected audio + audio copy in the no-map path); accurate -h (dropped never-wired -s/--deint/--hw/--mode); fifo alloc NULL-checked; g_muxed/g_muxed_bytes atomic (stats data race). 0.5.2: Option F COARSE half — re-anchor on return-from-outage: clear a slot's accumulated dup skew when it comes back after a black-slate, so a continuous-PTS feed re-syncs A/V on return (the source's advanced PTS lands at current output once stale skew is gone). Safe (outage>=slate exceeds cleared skew -> async input still forward). PTV_NO_REANCHOR=1 for A/B. 0.5.1: Option F skew made NON-DECREASING+capped (async input requires monotonic; a decreasing skew stalled the mux — 20fps-into-25fps repro). Fine-half only: rising dup drift rides async; the DECREASING re-anchor-on-return (full A/V re-sync after outage) needs a separate direct output-offset path (coarse half, TODO). 0.5.0: multiview A/V sync = software frame-synchronizer (Option F). Compositor publishes the MEASURED per-slot output-vs-content skew = out_time-(displayed_src-h0) of the frame each cell actually shows; the slot's audio rides it (existing async path), so A/V stays locked through jitter/drop/dup/interruption and RE-SYNCS on input return (shows current content). Reduces to ~0 on healthy 1:1 inputs (no regression). Replaces the dup-event counter (0.4.1), which missed drops/returns. Copy path protected by its monotonic-DTS clamp. 0.4.1: multiview per-slot audio skew = dup-event counter (was arithmetic+non-decreasing, which locked startup jitter -> later-priming slots' audio over-delayed); per-slot skew in PTV_DIAG. 0.4.0: MULTIVIEW (1/2/4-input mosaic — house-clock compositor, per-input jitter buffer + clock, per-slot audio/sub, parallel open); 0.3.0: multiple transcoded audio tracks + per-track -ac/-filter:a/-metadata + source fan-out; 0.2.3: monotonic-DTS clamp on copy path; 0.2.2: no -r preserves source FRAME rate (avg); 0.2.1: 33-bit PTS-wrap on copy-passthrough */


/* Diagnostics (env PTV_DIAG=1): per-second stage counters + slow-call
 * breadcrumbs to localize a stall. Temporary, gated, low-overhead (Rule 0). */
```

## Appendix — architecture sketch & version-string rationale (moved from the ptvencoder.c header, 2026-07-03)

Pull-based multi-stage pipeline (the professional model):

```
  demux ─video_q─▶ decode (free-run) ─frame_q─▶ output(master clock, sample
        ─audio_q─▶ audio (decode▶resample▶AAC) ──────────────────┐  & hold)
                                                         mux_q ◀──┴──▶ mux
```

- A free-running output clock is the master: a wall-paced timer in the output thread emits at
  the house rate no matter what upstream does.
- The frame synchronizer is sample-and-hold: decode runs free in its own thread and keeps the
  latest decoded frame current (frame_q, drop-oldest); each output tick samples it — repeat if
  decode is behind, drop intermediate frames if it is ahead. Source PTS is advisory; video
  output PTS is the tick counter, so source wrap/jump/gap is invisible to the output (no
  re-anchor needed — the pull model dissolves it).
- The encoder is downstream and never allowed to block the clock from draining input: if it
  stalls (e.g. NVENC blocking the caller under GPU load — the failure this design exists to
  survive), decode keeps running, the demuxer keeps draining the socket (dropping on a full
  queue), and a watchdog flags the stall.
- The mux is clock-locked and keeps emitting (dup-fill) so the TS never stops.
- Video and audio map onto one shared input anchor (h0) for the A/V start offset.

`PTVENCODER_VERSION` is ptvencoder's OWN version, independent of the FFmpeg git-describe string
(which, on the BtbN box build, reflects fresh-upstream + `git apply` and so does NOT encode which
patch revision is applied). Bump it by hand on each release so a deployed binary self-identifies
via the banner / `-version`.
