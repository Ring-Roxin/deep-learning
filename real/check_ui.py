"""Optional headless test. The local demo itself does not need Playwright."""
from pathlib import Path
import shutil
from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
    chrome=shutil.which('google-chrome') or shutil.which('chromium')
    browser=pw.chromium.launch(executable_path=chrome)
    page=browser.new_page()
    errors=[]
    page.on('pageerror',lambda error:errors.append(str(error)))
    for filename in ['viewer.html','replay.html']:
        page.goto(Path(filename).resolve().as_uri())
        assert page.locator('#rounds button').count()==11
        page.locator('#rounds button').nth(2).click()
        assert 'R2' in page.locator('#audit').inner_text()
        page.locator('#thresholds button').nth(1).click()
        assert '80%' in page.locator('#thresholds [aria-pressed=true]').inner_text()
        if filename=='replay.html':
            assert page.locator('#case option').count()==6
            for i in range(6):
                page.locator('#case').select_option(str(i))
                page.locator('#views button').nth(i).click()
                page.locator('#overlay').click()
                page.locator('#reset').click()
                page.wait_for_function('document.getElementById("proj").naturalWidth===640 && document.getElementById("ref").naturalWidth===640')
        for width in [390,1280]:
            page.set_viewport_size({'width':width,'height':890})
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth+1')
    assert not errors,errors
    browser.close()
    print('PASS browser interaction on static summary and local RGB-D replay, desktop and mobile widths')
