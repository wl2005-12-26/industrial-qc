import urllib.request,threading,time,webbrowser,runpy
url='http://127.0.0.1:8765/'
def ready():
 try:
  with urllib.request.urlopen(url+'health',timeout=1) as r:return r.status==200 and b'device' in r.read()
 except Exception:return False
def show():
 for _ in range(45):
  if ready():webbrowser.open(url);return
  time.sleep(1)
if ready():webbrowser.open(url)
else:
 threading.Thread(target=show,daemon=True).start()
 runpy.run_path('app.py',run_name='__main__')
