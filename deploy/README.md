# Run the briefings on time from the Oracle box

GitHub starts these jobs hours late. A timer on your own always-on box runs to the minute, and it follows Sydney daylight saving by itself. Not yet run on your box: do the test in step 4 before you rely on it.

1. Copy this folder to `~/pre-scan` on the box.
2. In that folder, run:

   ```
   python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
   ```

3. Create `~/.pre-scan.env` yourself, with your own values, then run `chmod 600 ~/.pre-scan.env`:

   ```
   GMAIL_APP_PASSWORD=
   GMAIL_SENDER=
   GMAIL_RECIPIENT=
   ```

4. Test one email: `bash deploy/run_session.sh asx`
5. Switch on the timers:

   ```
   mkdir -p ~/.config/systemd/user && cp deploy/*.service deploy/*.timer ~/.config/systemd/user/
   systemctl --user daemon-reload
   systemctl --user enable --now pre-scan-asx.timer pre-scan-us.timer
   loginctl enable-linger $USER
   ```

6. Once both have arrived on time for a week, disable the two briefing workflows on GitHub, or you will get each email twice.

**Undo:** `systemctl --user disable --now pre-scan-asx.timer pre-scan-us.timer`

| Email | Sydney time | Why then |
|---|---|---|
| ASX | 05:40 Mon-Fri | 20 minutes before your 06:00-07:00 session |
| US | 20:15 Mon-Fri | 45 minutes before your 21:00-22:15 order window |
