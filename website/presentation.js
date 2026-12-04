// Each page is an existing section of the project site. Keep its DOM and controls alive.
(() => {
  const pages = [...document.querySelectorAll('main > section[id]')];
  const prev = document.querySelector('#previous-page');
  const next = document.querySelector('#next-page');
  const full = document.querySelector('#fullscreen');
  const lang = document.querySelector('#language');
  const footer = document.querySelector('footer');
  let current = 0;

  function pageFromHash() {
    const value = location.hash.slice(1);
    const named = pages.findIndex(section => section.id === value);
    if (named >= 0) return named;
    const n = Number(value);
    return Number.isInteger(n) && n >= 1 && n <= pages.length ? n - 1 : 0;
  }

  function labelControls() {
    const zh = lang.value === 'zh';
    prev.textContent = zh ? '上一页' : 'Previous';
    next.textContent = zh ? '下一页' : 'Next';
    full.textContent = document.fullscreenElement
      ? (zh ? '退出全屏' : 'Exit full screen') : (zh ? '全屏' : 'Full screen');
    document.querySelector('#page-count').textContent = (current + 1) + ' / ' + pages.length;
  }

  function showPage() {
    current = pageFromHash();
    const active = pages[current];
    const moveFocus = pages.some(section => section !== active && section.contains(document.activeElement));
    pages.forEach(section => { section.hidden = section !== active; });
    footer.hidden = current !== pages.length - 1;
    prev.disabled = current === 0;
    next.disabled = current === pages.length - 1;
    if (moveFocus) {
      const heading = active.querySelector('h1,h2');
      heading.tabIndex = -1;
      heading.focus({preventScroll:true});
    }
    labelControls();
    window.scrollTo({top:0, behavior:'instant'});
  }

  function go(index) {
    if (index >= 0 && index < pages.length && index !== current) {
      location.hash = pages[index].id;
    }
  }

  document.body.classList.add('paged');
  document.querySelector('.pager').hidden = false;
  prev.onclick = () => go(current - 1);
  next.onclick = () => go(current + 1);
  full.hidden = !document.fullscreenEnabled;
  full.onclick = async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await document.documentElement.requestFullscreen();
    } catch { full.hidden = true; }
  };
  document.addEventListener('fullscreenchange', labelControls);
  lang.addEventListener('change', () => {
    labelControls();
    if (location.protocol === 'file:') return;
    const url = new URL(location.href);
    if (lang.value === 'zh') url.searchParams.set('lang', 'zh');
    else url.searchParams.delete('lang');
    history.replaceState(null, '', url);
  });
  window.addEventListener('hashchange', showPage);
  document.addEventListener('keydown', event => {
    if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey ||
        event.target.closest('select,input,textarea,[contenteditable="true"]')) return;
    if (event.key === ' ' && event.target.closest('button,a,summary')) return;
    const dest = {ArrowRight:current+1, PageDown:current+1, ' ':current+1,
      ArrowLeft:current-1, PageUp:current-1, Home:0, End:pages.length-1}[event.key];
    if (dest === undefined) return;
    event.preventDefault();
    go(dest);
  });
  showPage();
})();
