from __future__ import annotations

import argparse
import logging
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def setup_logging(level: str = "INFO"):
    logging.basicConfig(level=getattr(logging, level.upper()), format="%(asctime)s - %(levelname)s - %(message)s")


def start_detector_monitor(pcap_iface: str, duration: int, flows_out: Path, jar: Path, java_lib: Path, models_dir: Path, model_type: str = "rf") -> subprocess.Popen:
    """Start the project's capture_and_predict.py in monitor mode as a subprocess.

    Returns the Popen handle so the caller can wait for it.
    """
    cmd = [sys.executable, str(Path(__file__).resolve().parent / 'capture_and_predict.py'),
           '--monitor',
           '--interface', pcap_iface,
           '--capture-duration', str(duration),
           '--flows-out', str(flows_out),
           '--jar', str(jar),
           '--java-lib-path', str(java_lib),
           '--models-dir', str(models_dir),
           '--model-type', model_type,
           '--log-level', 'INFO']

    logger.info(f"Starting detector monitor: {' '.join(shlex.quote(p) for p in cmd)}")

    # Start process and stream output to the console
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    # Forward output in a background thread so it appears live
    def _forward_output(stream):
        assert stream is not None
        for line in stream:
            print(line, end='')

    threading.Thread(target=_forward_output, args=(proc.stdout,), daemon=True).start()
    return proc


def replay_with_tcpreplay(pcap: Path, iface: str, extra_args: Optional[str] = None) -> int:
    """Replay using tcpreplay if available. Returns the subprocess exit code."""
    tcpreplay = shutil.which('tcpreplay')
    if not tcpreplay:
        raise RuntimeError('tcpreplay not found on PATH')

    cmd = [tcpreplay, '-i', iface, str(pcap)]
    if extra_args:
        cmd = cmd + shlex.split(extra_args)

    logger.info(f"Running tcpreplay: {' '.join(cmd)}")
    proc = subprocess.run(cmd, check=False)
    return proc.returncode


def replay_with_scapy(pcap: Path, iface: Optional[str], speed: float = 1.0, no_timing: bool = False, batch_size: int = 1000, progress_interval: int = 0, use_sendpfast: bool = False):
    """Replay packets from pcap using scapy.

    speed: 1.0 = real-time, >1 faster, <1 slower (multiplier)
    no_timing: if True, ignore pcap timestamps and send as fast as possible in batches
    batch_size: number of packets to send per sendp() call when no_timing=True
    """
    try:
        from scapy.all import rdpcap, sendp
    except Exception as e:
        raise RuntimeError('scapy is required for scapy-based replay: pip install scapy') from e

    logger.info(f"Loading pcap: {pcap}")
    packets = rdpcap(str(pcap))
    if not packets:
        logger.warning('No packets found in pcap')
        return

    # Fast path: send as fast as possible in batches
    if no_timing:
        total = len(packets)
        logger.info(f"Sending {total} packets as fast as possible (batch_size={batch_size}) on iface={iface}")
        sent = 0
        next_print = progress_interval if progress_interval and progress_interval > 0 else None

        # Optionally try scapy.sendpfast for higher throughput
        if use_sendpfast:
            try:
                from scapy.all import sendpfast
                logger.info('Attempting sendpfast for high-performance send')
                # sendpfast can accept a list of packets; wrap in try/except
                try:
                    sendpfast(packets, iface=iface)
                    logger.info('sendpfast completed')
                    return
                except Exception as e:
                    logger.warning(f'sendpfast failed: {e} - falling back to chunked sendp')
            except Exception:
                logger.info('sendpfast not available in this Scapy build; falling back to chunked sendp')

        # send in chunks to avoid building huge intermediate structures
        for i in range(0, total, batch_size):
            chunk = packets[i:i + batch_size]
            try:
                sendp(chunk, iface=iface, inter=0, verbose=False)
                sent += len(chunk)
            except TypeError:
                # some scapy versions expect a single packet or a list-like; try sending one-by-one as fallback
                for pkt in chunk:
                    sendp(pkt, iface=iface, verbose=False)
                    sent += 1

            if next_print and sent >= next_print:
                logger.info(f"Sent {sent}/{total} packets")
                # advance next_print to the next threshold
                while next_print <= sent:
                    next_print += progress_interval

        # final summary
        if progress_interval and sent < total:
            logger.info(f"Sent {sent}/{total} packets")
        return

    # If packets have a time attribute, use inter-arrival; otherwise send with small delay
    raw_times = [getattr(p, 'time', None) for p in packets]

    # Coerce timestamp-like values to float to avoid Decimal/EDecimal issues
    times = []
    for t in raw_times:
        if t is None:
            times.append(None)
            continue
        try:
            times.append(float(t))
        except Exception:
            try:
                # fallback: convert via string
                times.append(float(str(t)))
            except Exception:
                times.append(None)

    has_times = all(t is not None for t in times)

    logger.info(f"Replaying {len(packets)} packets on iface={iface} speed={speed}")

    if has_times:
        # Normalize relative times (all entries in rel_times will be floats)
        start = float(times[0])
        rel_times = [float((t - start) / float(speed)) for t in times]
        last_t = 0.0
        sent = 0
        next_print = progress_interval if progress_interval and progress_interval > 0 else None
        for pkt, t in zip(packets, rel_times):
            to_sleep = float(t - last_t)
            if to_sleep > 0:
                time.sleep(to_sleep)
            sendp(pkt, iface=iface, verbose=False)
            last_t = float(t)
            sent += 1
            if next_print and sent >= next_print:
                logger.info(f"Sent {sent}/{len(packets)} packets")
                while next_print <= sent:
                    next_print += progress_interval
    else:
        # No timestamps - send with small gap
        gap = max(0.001, 0.001 / speed)
        sent = 0
        next_print = progress_interval if progress_interval and progress_interval > 0 else None
        for pkt in packets:
            sendp(pkt, iface=iface, verbose=False)
            sent += 1
            if next_print and sent >= next_print:
                logger.info(f"Sent {sent}/{len(packets)} packets")
                while next_print <= sent:
                    next_print += progress_interval
            time.sleep(gap)


def find_latest_prediction_csv(flows_out: Path) -> Optional[Path]:
    if not flows_out.exists():
        return None
    files = list(flows_out.glob('predictions_*.csv'))
    if not files:
        return None
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0]


def main():
    parser = argparse.ArgumentParser(description='PCAP Replay Simulator with detector integration')
    parser.add_argument('--pcap', required=True, help='PCAP file to replay')
    parser.add_argument('--iface', required=True, help='Network interface name to send packets on')
    parser.add_argument('--duration', type=int, default=30, help='Capture duration for the detector monitor (seconds)')
    parser.add_argument('--speed', type=float, default=1.0, help='Replay speed multiplier (1.0 = real-time)')
    parser.add_argument('--use-tcpreplay', action='store_true', help='Prefer tcpreplay if available')
    parser.add_argument('--start-detector', action='store_true', help='Start capture_and_predict.py in monitor mode before replay')
    parser.add_argument('--no-timing', action='store_true', help='Ignore pcap timestamps and send as fast as possible')
    parser.add_argument('--batch-size', type=int, default=1000, help='Batch size for fast sending when --no-timing is used')
    parser.add_argument('--progress-interval', type=int, default=0, help='Print progress every N packets (0 to disable)')
    parser.add_argument('--use-sendpfast', action='store_true', help='Try scapy.sendpfast for higher-performance sending (may not be available)')
    parser.add_argument('--estimate-throughput', action='store_true', help='Run a small sample send to estimate achievable packets/sec and total time')
    parser.add_argument('--sample-size', type=int, default=5000, help='Sample size for throughput estimation (packets)')
    parser.add_argument('--estimate-only', action='store_true', help='Run throughput estimate only and exit')

    # Detector args
    parser.add_argument('--detector-jar', type=str, default='../CICFlowMeter/target/SimpleFlowMeterV4-0.0.4-SNAPSHOT-jar-with-dependencies.jar', help='Path to SimpleFlowMeter jar for detector')
    parser.add_argument('--detector-java-lib', type=str, default='../CICFlowMeter/jnetpcap/win/jnetpcap-1.4.r1425', help='Path to jnetpcap native library folder')
    parser.add_argument('--detector-models', type=str, default='models', help='Models directory for detector')
    parser.add_argument('--flows-out', type=str, default='output', help='Flows output folder used by detector')
    parser.add_argument('--model-type', type=str, default='rf', choices=['rf','xgb','lgb','svm','iforest','kmeans'], help='Model type for detector')
    parser.add_argument('--log-level', type=str, default='INFO', help='Logging level')

    args = parser.parse_args()
    setup_logging(args.log_level)

    pcap = Path(args.pcap).resolve()
    if not pcap.exists():
        logger.error(f'PCAP file not found: {pcap}')
        sys.exit(1)

    flows_out = Path(args.flows_out).resolve()
    jar = Path(args.detector_jar).resolve()
    java_lib = Path(args.detector_java_lib).resolve()
    models_dir = Path(args.detector_models).resolve()
    use_sendpfast = bool(args.use_sendpfast)

    def estimate_throughput(pcap_path: Path, iface_name: str, sample_size: int, batch_size: int) -> Optional[float]:
        """Estimate achievable packets/sec by sending a small sample with no_timing batching.

        This will actually send packets on the interface for measurement. Returns pps or None on failure.
        """
        try:
            from scapy.all import rdpcap, sendp
        except Exception as e:
            logger.error('scapy required for throughput estimation: %s', e)
            return None

        pcap_pkts = rdpcap(str(pcap_path))
        if not pcap_pkts:
            logger.error('PCAP empty for throughput estimate')
            return None

        sample = pcap_pkts[:sample_size]
        if not sample:
            logger.error('No packets in sample for throughput estimate')
            return None

        logger.info(f'Beginning throughput estimate: sending {len(sample)} packets (batch_size={batch_size})')
        start = time.perf_counter()
        sent = 0
        try:
            for i in range(0, len(sample), batch_size):
                chunk = sample[i:i + batch_size]
                try:
                    sendp(chunk, iface=iface_name, inter=0, verbose=False)
                    sent += len(chunk)
                except TypeError:
                    for pkt in chunk:
                        sendp(pkt, iface=iface_name, verbose=False)
                        sent += 1
        except Exception as e:
            logger.warning(f'Error during throughput sample send: {e}')
            return None

        end = time.perf_counter()
        elapsed = max(1e-6, end - start)
        pps = sent / elapsed
        logger.info(f'Throughput sample: sent={sent} time={elapsed:.3f}s pps={pps:.1f}')
        return pps


    detector_proc = None
    try:
        if args.start_detector:
            # Ensure detector paths exist (jar and java_lib and models may be optional, but capture_and_predict requires them)
            if not jar.exists():
                logger.error(f'Detector jar not found: {jar}')
                sys.exit(1)
            if not java_lib.exists():
                logger.error(f'Detector java lib path not found: {java_lib}')
                sys.exit(1)
            if not models_dir.exists():
                logger.error(f'Detector models dir not found: {models_dir}')
                sys.exit(1)

            detector_proc = start_detector_monitor(args.iface, args.duration, flows_out, jar, java_lib, models_dir, args.model_type)
            # give the detector a few seconds to initialize
            logger.info('Waiting 4 seconds for detector to initialize...')
            time.sleep(4)

        if args.estimate_throughput:
            pps = estimate_throughput(pcap, args.iface, args.sample_size, args.batch_size)
            if pps:
                total_pkts = len(__import__('scapy.all').allprimitives.rdpcap(str(pcap))) if False else None
                # safer: read packet count without loading two copies previously
                try:
                    from scapy.all import rdpcap as _rd
                    total_pkts = len(_rd(str(pcap)))
                except Exception:
                    total_pkts = None

                if total_pkts:
                    est_time = total_pkts / pps
                    logger.info(f'Estimated total time at {pps:.1f} pps: {est_time:.1f}s for {total_pkts} packets')
                else:
                    logger.info(f'Estimated throughput: {pps:.1f} pps (total packet count unavailable)')

            if args.estimate_only:
                logger.info('Estimate-only mode: exiting')
                if detector_proc and detector_proc.poll() is None:
                    detector_proc.kill()
                return

        if args.use_tcpreplay:
            try:
                rc = replay_with_tcpreplay(pcap, args.iface)
                if rc != 0:
                    logger.warning(f'tcpreplay exited with code {rc}, you may try scapy fallback')
            except Exception as e:
                logger.warning(f'tcpreplay failed or not available: {e} - falling back to scapy')
                replay_with_scapy(pcap, args.iface, speed=args.speed, no_timing=args.no_timing, batch_size=args.batch_size, progress_interval=args.progress_interval, use_sendpfast=use_sendpfast)
        else:
            replay_with_scapy(pcap, args.iface, speed=args.speed, no_timing=args.no_timing, batch_size=args.batch_size, progress_interval=args.progress_interval, use_sendpfast=use_sendpfast)

        logger.info('Replay finished')

        # Wait for detector to finish capturing (if we started it)
        if detector_proc is not None:
            logger.info('Waiting for detector process to finish...')
            try:
                detector_proc.wait(timeout=args.duration + 15)
            except subprocess.TimeoutExpired:
                logger.warning('Detector did not exit in expected time; killing')
                detector_proc.kill()

        # Attempt to find latest predictions CSV and print a small summary
        latest = find_latest_prediction_csv(flows_out)
        if latest:
            logger.info(f'Latest predictions CSV: {latest}')
            try:
                import pandas as pd
                df = pd.read_csv(latest)
                logger.info(f'Prediction counts:\n{df["prediction"].value_counts().to_string()}')
            except Exception as e:
                logger.warning(f'Failed to read predictions CSV: {e}')
        else:
            logger.warning('No predictions CSV found in flows_out')

    except KeyboardInterrupt:
        logger.info('Interrupted by user')
        if detector_proc and detector_proc.poll() is None:
            detector_proc.kill()
        sys.exit(0)


if __name__ == '__main__':
    main()
