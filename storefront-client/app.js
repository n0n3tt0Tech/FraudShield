const API_BASE = "http://localhost:5000";

const products = [
  { id: "p1", name: "Wireless Earbuds Pro", category: "Audio", price: 6999, emoji: "🎧" },
  { id: "p2", name: "Smart Fitness Watch", category: "Wearables", price: 11999, emoji: "⌚" },
  { id: "p3", name: "Urban Backpack", category: "Accessories", price: 3499, emoji: "🎒" },
  { id: "p4", name: "Gaming Mouse X", category: "Gaming", price: 2499, emoji: "🖱️" },
  { id: "p5", name: "4K Webcam", category: "Electronics", price: 8999, emoji: "📷" },
  { id: "p6", name: "Portable Speaker", category: "Audio", price: 4999, emoji: "🔊" },
  { id: "p7", name: "Mechanical Keyboard", category: "Gaming", price: 10999, emoji: "⌨️" },
  { id: "p8", name: "Desk Lamp", category: "Home", price: 1250, emoji: "💡" },
];

const state = {
  cart: [],
  ipAddress: "unknown",
  txnDate: "",
  txnTime: "",
};

const $ = (id) => document.getElementById(id);

function money(v) {
  const n = Number(v || 0);
  return `PKR ${Math.round(n).toLocaleString("en-PK")}`;
}

function showOtpPanel(transactionId) {
  const panel = $("otpPanel");
  const checkout = $("checkout");
  if (checkout) checkout.style.display = "none";
  if (panel) panel.style.display = "block";
  $("otp_transaction_id").value = String(transactionId || "");
  $("otp_code").value = "";
  startOtpTimer(60);
}

let otpTimerId = null;
function startOtpTimer(seconds) {
  const timerEl = $("otpTimer");
  const resendBtn = $("otpResendBtn");
  let remaining = Number(seconds || 60);
  if (otpTimerId) window.clearInterval(otpTimerId);
  if (resendBtn) resendBtn.disabled = true;
  if (timerEl) timerEl.textContent = String(remaining);
  otpTimerId = window.setInterval(() => {
    remaining -= 1;
    if (timerEl) timerEl.textContent = String(Math.max(0, remaining));
    if (remaining <= 0) {
      window.clearInterval(otpTimerId);
      otpTimerId = null;
      if (resendBtn) resendBtn.disabled = false;
    }
  }, 1000);
}

function resetOtpUI() {
  const panel = $("otpPanel");
  const checkout = $("checkout");
  if (panel) panel.style.display = "none";
  if (checkout) checkout.style.display = "block";
  if (otpTimerId) window.clearInterval(otpTimerId);
  otpTimerId = null;
}

async function verifyOtp() {
  const btn = $("otpSubmitBtn");
  if (btn) btn.disabled = true;
  try {
    const transaction_id = $("otp_transaction_id").value.trim();
    const otp = $("otp_code").value.trim();
    const res = await fetch(`${API_BASE}/verify-otp`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ transaction_id, otp }),
    });
    const text = await res.text();
    const data = (() => {
      try {
        return JSON.parse(text || "{}");
      } catch {
        return { raw: text };
      }
    })();
    if (!res.ok || data.status !== "approved") {
      setResult(
        `<div><b>OTP verification failed.</b></div><div>${data.message || data.error || data.raw || "Invalid or expired OTP."}</div>`
      );
      return;
    }

    const quarantineNote = data.training_quarantined
      ? `<div style="margin-top:6px;"><b>Training safety:</b> This verified transaction was <b>quarantined</b> and will not be used for retraining.${
          data.training_quarantine_reason ? ` Reason: ${String(data.training_quarantine_reason)}` : ""
        }</div>`
      : "";

    setResult(
      `<div><b>Transaction verified.</b></div><div>${data.message || "Approved."}</div>${quarantineNote}`
    );
    state.cart = [];
    renderCart();
    resetOtpUI();
  } catch (err) {
    console.error(err);
    setResult(`<div><b>OTP verification failed.</b></div><div>${err.message || String(err)}</div>`);
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function resendOtp() {
  const btn = $("otpResendBtn");
  if (btn) btn.disabled = true;
  try {
    const transaction_id = $("otp_transaction_id").value.trim();
    const res = await fetch(`${API_BASE}/resend-otp`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ transaction_id }),
    });
    const text = await res.text();
    const data = (() => {
      try {
        return JSON.parse(text || "{}");
      } catch {
        return { raw: text };
      }
    })();
    if (!res.ok) {
      setResult(`<div><b>Failed to resend OTP.</b></div><div>${data.error || data.raw || "Unknown error"}</div>`);
      return;
    }
    setResult(`<div><b>OTP resent.</b></div><div>Please check your email.</div>`, true);
    startOtpTimer(60);
  } catch (err) {
    console.error(err);
    setResult(`<div><b>Failed to resend OTP.</b></div><div>${err.message || String(err)}</div>`);
  } finally {
    if (btn) btn.disabled = false;
  }
}

function cartTotals() {
  const subtotal = state.cart.reduce((acc, i) => acc + i.price * i.qty, 0);
  const tax = subtotal * 0.04;
  const delivery = subtotal >= 25000 ? 0 : state.cart.length > 0 ? 399 : 0;
  return { subtotal, tax, delivery, total: subtotal + tax + delivery };
}

function setResult(html, muted = false) {
  const box = $("resultBox");
  box.className = muted ? "result muted" : "result";
  box.innerHTML = html;
}

function incidentBadges(data) {
  if (!data || typeof data !== "object") return "";
  const tags = [];

  if (data.forced_otp_reason) {
    tags.push(`<span class="tag bad">Forced OTP: ${String(data.forced_otp_reason)}</span>`);
  }

  if (data.drift && typeof data.drift === "object") {
    const score = Number(data.drift.drift_score);
    const scoreStr = Number.isFinite(score) ? score.toFixed(2) : "N/A";
    const flags = [
      data.drift.amount_drift ? "amount" : null,
      data.drift.profile_drift ? "profile" : null,
    ].filter(Boolean);
    const flagStr = flags.length ? flags.join("+") : "none";
    tags.push(`<span class="tag">Drift: ${flagStr} (${scoreStr})</span>`);
  }

  return tags.length ? `<div style="margin-top:8px;">${tags.join(" ")}</div>` : "";
}

function renderProducts() {
  const grid = $("productsGrid");
  grid.innerHTML = "";
  for (const p of products) {
    const card = document.createElement("article");
    card.className = "card";
    card.innerHTML = `
      <div class="thumb">${p.emoji}</div>
      <div class="title">${p.name}</div>
      <div class="meta">${p.category}</div>
      <div class="price">${money(p.price)}</div>
      <button class="btn-add" data-id="${p.id}">Add to cart</button>
    `;
    grid.appendChild(card);
  }

  grid.addEventListener("click", (e) => {
    const target = e.target;
    if (!(target instanceof HTMLElement)) return;
    const id = target.getAttribute("data-id");
    if (!id) return;
    addToCart(id);
  });
}

function addToCart(id) {
  const p = products.find((x) => x.id === id);
  if (!p) return;
  const existing = state.cart.find((x) => x.id === id);
  if (existing) existing.qty += 1;
  else state.cart.push({ ...p, qty: 1 });
  renderCart();
}

function changeQty(id, delta) {
  const row = state.cart.find((x) => x.id === id);
  if (!row) return;
  row.qty += delta;
  if (row.qty <= 0) state.cart = state.cart.filter((x) => x.id !== id);
  renderCart();
}

function renderCart() {
  const wrap = $("cartItems");
  if (state.cart.length === 0) {
    wrap.innerHTML = `<div class="muted">Cart is empty.</div>`;
  } else {
    wrap.innerHTML = state.cart
      .map(
        (item) => `
        <div class="cart-item">
          <div>
            <div><b>${item.name}</b></div>
            <div class="meta">${money(item.price)} each</div>
          </div>
          <div class="qty-row">
            <button class="qty-btn" data-q="-1" data-id="${item.id}">-</button>
            <span>${item.qty}</span>
            <button class="qty-btn" data-q="1" data-id="${item.id}">+</button>
          </div>
        </div>
      `
      )
      .join("");
  }

  wrap.onclick = (e) => {
    const target = e.target;
    if (!(target instanceof HTMLElement)) return;
    const id = target.getAttribute("data-id");
    const q = Number(target.getAttribute("data-q"));
    if (!id || !Number.isFinite(q)) return;
    changeQty(id, q);
  };

  const t = cartTotals();
  $("subtotal").textContent = money(t.subtotal);
  $("tax").textContent = money(t.tax);
  $("delivery").textContent = t.delivery === 0 ? "Free" : money(t.delivery);
  $("total").textContent = money(t.total);
}

async function loadClientContext() {
  try {
    const res = await fetch(`${API_BASE}/client-context`);
    if (!res.ok) throw new Error("client-context failed");
    const data = await res.json();
    const ipLocation = String(data.ip_location || "Unknown");
    const city = ipLocation.split(",")[0].trim() || "Karachi";
    $("ip_location").value = ipLocation;
    $("device_location").value = city;
    state.ipAddress = String(data.ip_address || "unknown");
    $("ipAddress").textContent = state.ipAddress;
  } catch (err) {
    $("ip_location").value = "Unknown";
    $("device_location").value = "Karachi";
    $("ipAddress").textContent = "unknown";
    console.error(err);
  }
}

function requiredInput(id, label) {
  const value = $(id).value.trim();
  if (!value) throw new Error(`${label} is required.`);
  return value;
}

function validateForm() {
  if (state.cart.length === 0) throw new Error("Add at least one item before checkout.");
  requiredInput("cardholder_name", "Card holder name");

  const cardDigits = requiredInput("card_number", "Card number").replace(/\D/g, "");
  if (cardDigits.length < 13 || cardDigits.length > 19) {
    throw new Error("Card number must be 13-19 digits.");
  }

  const cvv = requiredInput("cvv", "CVV");
  if (!/^\d{3,4}$/.test(cvv)) throw new Error("CVV must be 3 or 4 digits.");

  const month = Number(requiredInput("expiry_month", "Expiry month"));
  if (!Number.isInteger(month) || month < 1 || month > 12) {
    throw new Error("Expiry month must be between 1 and 12.");
  }

  const year = Number(requiredInput("expiry_year", "Expiry year"));
  const now = new Date();
  const currentYear = now.getFullYear();
  const currentMonth = now.getMonth() + 1;
  if (!Number.isInteger(year) || year < currentYear || year > currentYear + 25) {
    throw new Error("Expiry year is invalid.");
  }
  if (year === currentYear && month < currentMonth) {
    throw new Error("Card is expired (month/year).");
  }

  requiredInput("transaction_channel", "Transaction channel");
  requiredInput("payment_method", "Payment method");
  requiredInput("merchant_category", "Merchant category");
  requiredInput("device_type", "Device type");

  requiredInput("device_location", "Device location");
  requiredInput("ip_location", "IP location");

  const totals = cartTotals();
  const total = Number(totals.total.toFixed(2));
  if (total < 1000) {
    throw new Error("Total amount must be at least PKR 1,000.");
  }
}

function buildPayload() {
  const totals = cartTotals();
  const now = new Date();
  const date = ($("txn_date")?.value || "").trim() || now.toISOString().slice(0, 10);
  const timeRaw = ($("txn_time")?.value || "").trim();
  const time = timeRaw ? (timeRaw.length === 5 ? `${timeRaw}:00` : timeRaw) : now.toTimeString().slice(0, 8);
  const ts = `${date} ${time}`;
  return {
    amount: Number(totals.total.toFixed(2)),
    transaction_channel: $("transaction_channel").value.trim(),
    payment_method: $("payment_method").value.trim(),
    date,
    time,
    timestamp: ts,
    merchant_category: $("merchant_category").value.trim(),
    currency: "PKR",
    device_type: $("device_type").value.trim(),
    device_location: $("device_location").value.trim(),
    ip_location: $("ip_location").value.trim(),
    cardholder_name: $("cardholder_name").value.trim(),
    card_number: $("card_number").value.replace(/\s+/g, ""),
    cvv: $("cvv").value.trim(),
    expiry_month: Number($("expiry_month").value),
    expiry_year: Number($("expiry_year").value),
  };
}

function decisionTags(data) {
  const cardStage = data.status === "declined"
    ? `<span class="tag bad">Card Layer Declined</span>`
    : `<span class="tag ok">Card Layer Passed</span>`;

  const modelStage =
    data.is_anomaly === true
      ? `<span class="tag bad">Model: Fraud</span>`
      : data.is_anomaly === false
        ? `<span class="tag ok">Model: Legit</span>`
        : `<span class="tag">Model: Not Run</span>`;

  return `${cardStage} ${modelStage}`;
}

async function submitTransaction() {
  const btn = $("submitBtn");
  btn.disabled = true;
  btn.textContent = "Processing...";
  try {
    validateForm();
    const payload = buildPayload();
    const res = await fetch(`${API_BASE}/transaction`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await res.json();
    if (!res.ok) {
      setResult(`
        <div><b>Request failed (${res.status})</b> ${decisionTags(data)}</div>
        <div>Reason: ${data.reason || data.error || "Unknown error"}</div>
      `);
      return;
    }

    if (data && data.status === "otp_required") {
      const reasonLine = data.forced_otp_reason
        ? `<div><b>Reason:</b> ${String(data.forced_otp_reason)}</div>`
        : `<div>Check your email and enter the OTP to verify.</div>`;
      setResult(`<div><b>OTP required.</b></div>${reasonLine}${incidentBadges(data)}`, true);
      showOtpPanel(data.transaction_id);
      return;
    }

    setResult(`
      <div><b>Transaction submitted successfully.</b> ${decisionTags(data)}</div>
      <div>Verified user: <b>${data.user_id || "N/A"}</b> (${data.user_category || "unknown"})</div>
      <div>Card type: <b>${data.card_type || "N/A"}</b> • New card: <b>${String(data.is_new_card ?? "N/A")}</b></div>
      <div>Risk band: <b>${data.risk_band || "N/A"}</b></div>
      <div>Reconstruction error: <b>${
        typeof data.reconstruction_error === "number" ? data.reconstruction_error.toFixed(6) : "N/A"
      }</b></div>
      <div>Threshold: <b>${
        typeof data.threshold === "number" ? data.threshold.toFixed(6) : "N/A"
      }</b></div>
      <div>Fraud rule: <b>${data.fraud_rule || "none"}</b></div>
      ${incidentBadges(data)}
    `);
  } catch (err) {
    setResult(`<b>Validation error:</b> ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Submit Transaction";
  }
}

function init() {
  renderProducts();
  renderCart();
  loadClientContext();
  $("transaction_channel").value = "ecommerce";
  $("payment_method").value = "card";
  $("device_type").value = "mobile";
  $("merchant_category").value = "electronics";
  const now = new Date();
  const d = now.toISOString().slice(0, 10);
  const t = now.toTimeString().slice(0, 8);
  const dateEl = $("txn_date");
  const timeEl = $("txn_time");
  if (dateEl) dateEl.value = d;
  if (timeEl) timeEl.value = t;
  const otpSubmitBtn = $("otpSubmitBtn");
  const otpResendBtn = $("otpResendBtn");
  if (otpSubmitBtn) otpSubmitBtn.addEventListener("click", () => void verifyOtp());
  if (otpResendBtn) otpResendBtn.addEventListener("click", () => void resendOtp());
  $("submitBtn").addEventListener("click", submitTransaction);
}

init();
