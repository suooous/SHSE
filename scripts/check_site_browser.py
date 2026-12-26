"""Check the project page in Chromium, including responsive layout and media.

Optional development dependency: playwright and its Chromium browser.
Start a static website server first. This check does not run a policy or simulator.
"""
import argparse
import json
from pathlib import Path
from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8765')
    parser.add_argument('--output', type=Path, default=Path('validation'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    errors, failed_responses = [], []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, args=['--no-sandbox'])
        context = browser.new_context(viewport={'width': 1440, 'height': 1000}, device_scale_factor=1,
                                      reduced_motion='reduce')
        context.grant_permissions(['clipboard-read', 'clipboard-write'])
        page = context.new_page()
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.on('response', lambda response: failed_responses.append(response.url) if response.status >= 400 else None)
        page.goto(args.base_url, wait_until='networkidle')
        # Force below-the-fold lazy images to finish before full-page screenshots.
        page.locator('.paper-figure img').evaluate_all('(images) => images.forEach(image => image.loading = "eager")')
        page.wait_for_function('Array.from(document.querySelectorAll(".paper-figure img")).every(image => image.complete && image.naturalWidth > 0)')
        assert page.locator('.paper-figure').count() == 4
        page.screenshot(path=str(args.output / 'website-desktop.png'), full_page=True)
        page.screenshot(path=str(args.output / 'website-hero.png'))

        page.get_by_role('tab', name='SHSE-P', exact=True).focus()
        page.keyboard.press('ArrowRight')
        assert page.locator('#next-target').inner_text() == 'Target B'
        assert page.locator('#guidance-panel').get_attribute('aria-labelledby') == 'guidance-r'
        page.keyboard.press('Home')
        assert page.locator('#next-target').inner_text() == 'Target A'

        page.get_by_text('Read the full abstract', exact=False).click()
        assert page.locator('.abstract-details').get_attribute('open') is not None
        page.get_by_text('Read the full abstract', exact=False).click()

        viewer = page.locator('#figure-viewer')
        for figure in page.locator('[data-figure]').all():
            figure.click()
            assert viewer.is_visible()
            page.wait_for_function('document.querySelector("#viewer-image").complete && document.querySelector("#viewer-image").naturalWidth > 0')
            page.get_by_role('button', name='Zoom in', exact=True).click()
            assert 'zoomed' in page.locator('#viewer-stage').get_attribute('class')
            page.get_by_role('button', name='Fit to screen', exact=True).click()
            page.keyboard.press('Escape')
            assert not viewer.is_visible()
            page.wait_for_function('!document.documentElement.classList.contains("modal-open")')
            assert figure.evaluate('(link) => document.activeElement === link')

        videos = {}
        for case in ['rescue', 'loss']:
            page.locator(f'#demo-{case}').click()
            video = page.locator(f'#panel-{case} video')
            video.evaluate('(video) => { video.muted = true; return video.play(); }')
            page.wait_for_function('(id) => document.querySelector(id).currentTime > 0.2', arg=f'#panel-{case} video')
            state = video.evaluate('(video) => ({time: video.currentTime, duration: video.duration, ready: video.readyState, width: video.videoWidth, height: video.videoHeight, error: video.error?.message || null})')
            assert not state['error'] and state['ready'] >= 2, state
            assert abs(state['duration'] - 18.55) < 0.1, state
            videos[case] = state
        page.locator('#demo-rescue').click()
        assert page.locator('#panel-loss video').evaluate('(video) => video.paused')
        page.locator('#panel-rescue video').evaluate('(video) => { video.pause(); video.currentTime = 0; }')
        page.get_by_role('button', name='Copy quick start commands', exact=True).click()
        assert page.evaluate('navigator.clipboard.readText()') == page.locator('#quickstart').inner_text()
        page.get_by_role('button', name='Copy BibTeX citation', exact=True).click()
        assert page.evaluate('navigator.clipboard.readText()') == page.locator('#bibtex').inner_text()

        layouts = []
        for width in [320, 390, 768, 1440]:
            page.set_viewport_size({'width': width, 'height': 844 if width < 760 else 1000})
            page.wait_for_timeout(80)
            layout = page.evaluate('({width: innerWidth, scrollWidth: document.documentElement.scrollWidth})')
            assert layout['scrollWidth'] <= width, layout
            layouts.append(layout)
        page.set_viewport_size({'width': 390, 'height': 844})
        page.get_by_role('button', name='Toggle navigation').click()
        assert page.locator('.nav-links').is_visible()
        page.get_by_role('navigation').get_by_role('link', name='Videos', exact=True).click()
        assert page.locator('.nav-toggle').get_attribute('aria-expanded') == 'false'
        page.locator('[data-figure]').first.click()
        page.get_by_role('button', name='Zoom in', exact=True).click()
        assert page.locator('#viewer-stage').evaluate('(stage) => stage.scrollWidth > stage.clientWidth')
        page.get_by_role('button', name='Close figure viewer', exact=True).click()
        page.evaluate('window.scrollTo(0, 0)')
        page.wait_for_timeout(150)
        page.screenshot(path=str(args.output / 'website-mobile.png'), full_page=True)
        assert not errors, errors
        assert not failed_responses, failed_responses
        report = {
            'design': 'Paper-centered SHSE project page, four published figures',
            'desktop': '1440x1000', 'mobile': '390x844', 'layouts': layouts,
            'paper_figures_loaded': 4, 'javascript_errors': errors,
            'failed_local_responses': failed_responses, 'videos': videos,
            'tests': ['desktop and mobile screenshots', 'four responsive widths without page overflow',
                      'all four published figures loaded', 'guidance tabs and arrow-key navigation',
                      'full abstract disclosure', 'four figure viewers, zoom, Escape and focus restoration',
                      'mobile figure zoom and close button', 'both videos decoded and played',
                      'inactive video paused on case switch', 'quickstart and citation clipboard copy',
                      'mobile navigation open, anchor jump and close']
        }
        (args.output / 'browser.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2))
        browser.close()


if __name__ == '__main__':
    main()
