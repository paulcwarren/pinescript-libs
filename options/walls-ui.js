(function () {
  const form = document.getElementById("lookupForm");
  const tickerInput = document.getElementById("tickerInput");
  const status = document.getElementById("status");
  const strikeRows = document.getElementById("strikeRows");
  const periodButtons = [...document.querySelectorAll(".period-button")];
  const periodLabels = { shortTerm: "S/T", eow: "EOW", opex: "Next OPEX" };
  const periodDateIds = { shortTerm: "dateShortTerm", eow: "dateEow", opex: "dateOpex" };
  let activeTicker = "";
  let activePeriod = "shortTerm";

  const isNewData = typeof wallsData !== "undefined" && wallsData.schemaVersion === 2;
  const tickerData = isNewData ? wallsData.tickers || {} : (typeof wallsData !== "undefined" ? wallsData : {});

  function money(value, compact) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return "N/A";
    const n = Number(value);
    const sign = n < 0 ? "−" : "";
    const abs = Math.abs(n);
    if (compact && abs >= 1_000_000) return `${sign}$${(abs / 1_000_000).toFixed(2)}M`;
    if (compact && abs >= 1_000) return `${sign}$${(abs / 1_000).toFixed(1)}K`;
    return `${sign}$${abs.toFixed(2)}`;
  }

  function price(value) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return "N/A";
    return `$${Number(value).toFixed(2).replace(/\.00$/, "")}`;
  }

  function setStatus(message, isError) {
    status.textContent = message || "";
    status.classList.toggle("error", Boolean(isError));
    status.classList.toggle("warning", !isError && Boolean(message));
  }

  function setTop(spot, callWall, putWall, gammaFlip, netGex) {
    document.getElementById("topSpot").textContent = price(spot);
    document.getElementById("topCall").textContent = callWall == null ? "N/A" : price(callWall);
    document.getElementById("topPut").textContent = putWall == null ? "N/A" : price(putWall);
    document.getElementById("topFlip").textContent = gammaFlip == null ? "N/A" : price(gammaFlip);
    const net = document.getElementById("topNet");
    net.textContent = money(netGex, true);
    net.classList.toggle("positive", Number(netGex) >= 0);
    net.classList.toggle("negative", Number(netGex) < 0);
  }

  function setMetrics(spot, period) {
    document.getElementById("metricSpot").textContent = price(spot);
    document.getElementById("metricCall").textContent = period.callWall == null ? "N/A" : price(period.callWall);
    document.getElementById("metricPut").textContent = period.putWall == null ? "N/A" : price(period.putWall);
    document.getElementById("metricFlip").textContent = period.gammaFlip == null ? "N/A" : price(period.gammaFlip);
    const net = document.getElementById("metricNet");
    net.textContent = money(period.netGex, true);
    net.style.color = Number(period.netGex) >= 0 ? "var(--green)" : "var(--red)";
    document.getElementById("callDetail").textContent = period.callWallGex == null
      ? "Largest positive call GEX"
      : `${money(period.callWallGex, true)} at call wall`;
    document.getElementById("putDetail").textContent = period.putWallGex == null
      ? "Largest negative put GEX"
      : `${money(period.putWallGex, true)} at put wall`;
  }

  function renderChart(ticker, periodName, period) {
    const rows = period.strikes || [];
    if (!rows.length) {
      strikeRows.innerHTML = '<div class="empty">No usable gamma/open-interest rows for this expiration.</div>';
      return;
    }
    const maxAbs = Math.max(1, ...rows.flatMap((row) => [Math.abs(Number(row.callGex) || 0), Math.abs(Number(row.putGex) || 0)]));
    const callWall = Number(period.callWall);
    const putWall = Number(period.putWall);
    strikeRows.innerHTML = rows.map((row) => {
      const call = Number(row.callGex) || 0;
      const put = Number(row.putGex) || 0;
      const callWidth = Math.max(0, Math.min(100, Math.abs(call) / maxAbs * 100));
      const putWidth = Math.max(0, Math.min(100, Math.abs(put) / maxAbs * 100));
      const strikeClass = row.strike === callWall ? "call-wall" : (row.strike === putWall ? "put-wall" : "");
      const callTip = `Call GEX ${money(call, true)}`;
      const putTip = `Put GEX ${money(put, true)}`;
      return `<div class="strike-row">
        <div class="bar-side put" title="${putTip}"><span class="bar-value">${put ? money(put, true) : ""}</span><i class="bar put" style="width:${putWidth}%"></i></div>
        <div class="strike ${strikeClass}" title="${strikeClass ? (strikeClass === "call-wall" ? "Call wall" : "Put wall") : "Strike"}">${price(row.strike)}</div>
        <div class="bar-side call" title="${callTip}"><i class="bar call" style="width:${callWidth}%"></i><span class="bar-value">${call ? money(call, true) : ""}</span></div>
      </div>`;
    }).join("");
    document.getElementById("chartTitle").textContent = `Gamma Exposure by Strike — ${ticker}`;
    document.getElementById("chartSubtitle").textContent = `${periodLabels[periodName]} · ${period.expiration} · strongest strikes, walls included`;
  }

  function updatePeriodButtons(data) {
    periodButtons.forEach((button) => {
      const name = button.dataset.period;
      const period = data.periods?.[name];
      button.disabled = !period;
      button.classList.toggle("active", name === activePeriod && Boolean(period));
      document.getElementById(periodDateIds[name]).textContent = period?.expiration || "unavailable";
    });
  }

  function displayTicker(ticker) {
    activeTicker = ticker;
    const data = tickerData[ticker];
    if (!data) {
      setTop(null, null, null, null, null);
      ["metricSpot", "metricCall", "metricPut", "metricFlip", "metricNet"].forEach((id) => {
        document.getElementById(id).textContent = "N/A";
      });
      setStatus(`No cached Alpaca options data for ${ticker}.`, true);
      document.getElementById("chartTitle").textContent = `Gamma Exposure by Strike — ${ticker}`;
      document.getElementById("chartSubtitle").textContent = "No data in the latest snapshot";
      strikeRows.innerHTML = '<div class="empty">Ticker not present in the latest snapshot.</div>';
      return;
    }
    activeTicker = ticker;
    document.getElementById("asOf").textContent = isNewData
      ? `Data generated ${new Date(wallsData.generatedAt).toLocaleString()} · market date ${wallsData.marketDate}`
      : "Waiting for first Alpaca GEX snapshot";

    if (!isNewData || !data.periods) {
      const oldWalls = activePeriod === "opex" ? data.anchor : data.tactical;
      const oldCall = oldWalls?.call ?? null;
      const oldPut = oldWalls?.put ?? null;
      setTop(data.spot, oldCall, oldPut, null, Number(data.net_gex_bn || 0) * 1_000_000);
      document.getElementById("metricSpot").textContent = price(data.spot);
      document.getElementById("metricCall").textContent = oldCall == null ? "N/A" : price(oldCall);
      document.getElementById("metricPut").textContent = oldPut == null ? "N/A" : price(oldPut);
      document.getElementById("metricFlip").textContent = "N/A";
      document.getElementById("metricNet").textContent = money(Number(data.net_gex_bn || 0) * 1_000_000, true);
      document.getElementById("chartTitle").textContent = `Existing cached walls — ${ticker}`;
      document.getElementById("chartSubtitle").textContent = "Legacy snapshot; chart data will appear after the Alpaca workflow runs.";
      strikeRows.innerHTML = '<div class="empty">The current file has wall levels only; it does not contain per-strike GEX bars.</div>';
      periodButtons.forEach((button) => {
        const period = button.dataset.period;
        button.disabled = false;
        button.classList.toggle("active", period === activePeriod);
        document.getElementById(periodDateIds[period]).textContent = "legacy";
      });
      setStatus("Using the existing cached payload until the first Alpaca run publishes the new schema.", false);
      return;
    }

    updatePeriodButtons(data);
    const available = ["shortTerm", "eow", "opex"].filter((name) => data.periods[name]);
    if (!data.periods[activePeriod]) activePeriod = available[0] || "shortTerm";
    const period = data.periods[activePeriod];
    if (!period) {
      setStatus(`${ticker} has no usable options for S/T, EOW, or next OPEX.`, true);
      strikeRows.innerHTML = '<div class="empty">No exposure profile is available.</div>';
      return;
    }
    updatePeriodButtons(data);
    setMetrics(data.spot, period);
    setTop(data.spot, period.callWall, period.putWall, period.gammaFlip, period.netGex);
    renderChart(ticker, activePeriod, period);
    const oiDate = period.openInterestDate ? ` · OI as of ${period.openInterestDate}` : "";
    const feed = period.feed ? ` · ${period.feed.toUpperCase()} feed` : "";
    const missing = (period.contractsMissingGamma || period.contractsMissingOpenInterest)
      ? ` · skipped ${period.contractsMissingGamma || 0} missing gamma, ${period.contractsMissingOpenInterest || 0} missing OI`
      : "";
    const estimated = period.contractsGammaEstimated
      ? ` · estimated gamma for ${period.contractsGammaEstimated} contracts`
      : "";
    setStatus(`Using ${period.contractsUsed} contracts${oiDate}${feed}${missing}${estimated}`, false);
  }

  function populateTickerList() {
    const datalist = document.getElementById("tickerChoices");
    datalist.innerHTML = Object.keys(tickerData).sort().map((ticker) => `<option value="${ticker}"></option>`).join("");
  }

  function focusTickerInput() {
    tickerInput.focus({ preventScroll: true });
  }

  // Keep quick ticker entry ready after using page controls, as in the old lookup.
  document.addEventListener("click", focusTickerInput);

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const ticker = tickerInput.value.toUpperCase().trim();
    if (!/^[A-Z0-9.\-]{1,12}$/.test(ticker)) {
      setStatus("Enter a valid ticker symbol.", true);
      tickerInput.select();
      return;
    }
    activePeriod = "shortTerm";
    displayTicker(ticker);
    tickerInput.value = "";
    focusTickerInput();
  });

  periodButtons.forEach((button) => button.addEventListener("click", () => {
    if (button.disabled || !activeTicker) return;
    activePeriod = button.dataset.period;
    displayTicker(activeTicker);
  }));

  populateTickerList();
  if (typeof wallsData === "undefined") {
    setStatus("The generated options data file is missing.", true);
  } else {
    displayTicker("QQQ");
  }
  focusTickerInput();
  tickerInput.select();
})();
