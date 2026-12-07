FROM python:3.12
COPY history/ /tmp/history/
RUN mkdir /app && find /tmp/history -type f -exec chmod 0644 {} + && bash /tmp/history/make.sh && rm -rf /tmp/history \
    && git config --system --add safe.directory /app && git config --system user.name "You" && git config --system user.email "you@example.com"
WORKDIR /app
