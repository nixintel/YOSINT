"""The 'streams' service: python manage.py run_streams. Runs until it gets SIGTERM (docker compose stop)."""

import logging
import signal
import threading
import time

from django.core.management.base import BaseCommand
from django.db import close_old_connections

log = logging.getLogger("cameras.supervisor")


class Command(BaseCommand):
    help = "Watch live camera feeds: one process per enabled camera."

    def add_arguments(self, parser):
        parser.add_argument("--interval", type=float, default=5.0, help="Seconds between checks (default 5).")

    def handle(self, *args, **opts):
        from cameras.models import Camera
        from cameras.services import beat, publish_usb_devices, purge_old_events
        from cameras.supervisor import Supervisor
        from cameras.ytdlp_update import periodic_check, publish_streams_version
        from vision.usb import list_devices

        stop = threading.Event()
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        signal.signal(signal.SIGINT, lambda *_: stop.set())

        # anything still marked live is left over from before a restart
        Camera.objects.exclude(state=Camera.STOPPED).update(state=Camera.STOPPED, fps_in=0, fps_analysed=0)
        sup = Supervisor()
        last_purge = last_usb_scan = 0.0
        self.stdout.write("Streams supervisor running.")
        try:
            while not stop.is_set():
                close_old_connections()
                try:
                    sup.reconcile()
                    beat()
                except Exception:  # e.g. the database restarting: log, keep going, try again next round
                    log.exception("Reconcile failed")
                if time.monotonic() - last_usb_scan > 15:  # webcams this container can see, for the camera form
                    last_usb_scan = time.monotonic()
                    try:
                        publish_usb_devices(list_devices())
                    except Exception:
                        log.exception("Listing USB webcams failed")
                try:  # which yt-dlp the cameras use, and (every 6 h) whether GitHub has a newer one
                    publish_streams_version()
                    periodic_check()
                except Exception:
                    log.exception("yt-dlp version check failed")
                if time.monotonic() - last_purge > 3600:
                    last_purge = time.monotonic()
                    try:
                        n = purge_old_events()
                        if n:
                            log.info("Deleted %d old camera alert(s)", n)
                    except Exception:
                        log.exception("Purging old alerts failed")
                stop.wait(opts["interval"])
        finally:
            self.stdout.write("Stopping cameras…")
            sup.stop_all()
            close_old_connections()
            Camera.objects.exclude(state=Camera.STOPPED).update(state=Camera.STOPPED, fps_in=0, fps_analysed=0)
