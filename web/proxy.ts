import { NextResponse, type NextRequest } from "next/server";

/** Security headers for every page. Scripts run only with this request's nonce. */
export function proxy(request: NextRequest) {
  const nonce = btoa(crypto.randomUUID());
  const development = process.env.NODE_ENV === "development";
  // Paddle's checkout runs on a page of its own, so nothing else has to allow it.
  const pays = request.nextUrl.pathname === "/pay";
  const paddle = (...names: string[]) => (pays ? " " + names.map((name) => `https://${name}.paddle.com`).join(" ") : "");
  const policy = [
    "default-src 'self'",
    `script-src 'self' 'nonce-${nonce}' 'strict-dynamic'${development ? " 'unsafe-eval'" : ""}`,
    `style-src 'self' 'unsafe-inline'${paddle("cdn", "sandbox-cdn")}`,
    `img-src 'self' blob: data:${paddle("cdn", "sandbox-cdn")}`,
    "font-src 'self'",
    "media-src 'self'",
    `connect-src 'self'${development ? " ws:" : ""}${paddle("cdn", "sandbox-cdn", "checkout-service", "sandbox-checkout-service")}`,
    `frame-src 'self'${paddle("buy", "sandbox-buy")}`,
    "object-src 'none'",
    "base-uri 'none'",
    "form-action 'self'",
    "frame-ancestors 'none'",
  ].join("; ");
  const headers = new Headers(request.headers);
  headers.set("x-nonce", nonce);
  headers.set("Content-Security-Policy", policy);
  const response = NextResponse.next({ request: { headers } });
  response.headers.set("Content-Security-Policy", policy);
  response.headers.set("X-Content-Type-Options", "nosniff");
  response.headers.set("X-Frame-Options", "DENY");
  response.headers.set("Referrer-Policy", "same-origin");
  response.headers.set("Permissions-Policy", "camera=(), microphone=(), geolocation=()");
  if (request.nextUrl.protocol === "https:") {
    response.headers.set("Strict-Transport-Security", "max-age=31536000; includeSubDomains");
  }
  return response;
}

export const config = { matcher: ["/((?!api/|_next/static|_next/image|samples/|fire/|kit/|favicon).*)"] };
