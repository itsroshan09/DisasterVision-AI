import com.sun.net.httpserver.*;
import java.awt.Rectangle;
import java.awt.image.BufferedImage;
import java.io.*;
import java.net.*;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;
import javax.imageio.ImageIO;
import static java.nio.charset.StandardCharsets.UTF_8;

public class Server {
    static Forest model;
    static boolean custom;
    static final Semaphore slots=new Semaphore(2);
    static final int LIMIT=32*1024*1024;

    public static void main(String[] args) throws Exception {
        ImageIO.setUseCache(false);
        int port=Integer.parseInt(System.getenv().getOrDefault("PORT","8080"));
        String host=System.getenv().getOrDefault("HOST","127.0.0.1");
        custom=System.getenv("MODEL")!=null;
        model=custom?Forest.load(Path.of(System.getenv("MODEL"))):Vision.baseline();
        var server=HttpServer.create(new InetSocketAddress(host,port),32);
        server.createContext("/",Server::handle);
        server.setExecutor(Executors.newFixedThreadPool(6));
        server.start();
        System.out.println("DisasterVision AI at http://"+host+":"+port);
    }
    static void send(HttpExchange e,int status,String type,String payload) throws IOException {
        byte[] data=payload.getBytes(UTF_8);
        var h=e.getResponseHeaders();
        h.set("Content-Type",type+"; charset=utf-8");
        h.set("Cache-Control","no-store");
        h.set("X-Content-Type-Options","nosniff");
        h.set("Content-Security-Policy","default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'");
        e.sendResponseHeaders(status,data.length);
        e.getResponseBody().write(data);
    }
    static void handle(HttpExchange e) throws IOException {
        try {
            String path=e.getRequestURI().getPath();
            if(path.equals("/api/analyze")) {
                if(!e.getRequestMethod().equals("POST")) {send(e,405,"text/plain","POST required");return;}
                if(!"application/octet-stream".equals(e.getRequestHeaders().getFirst("Content-Type"))) {
                    send(e,415,"text/plain","Expected application/octet-stream");return;
                }
                if(!slots.tryAcquire()) {send(e,429,"text/plain","Busy. Please retry shortly.");return;}
                try {
                    byte[] body=e.getRequestBody().readNBytes(LIMIT+1);
                    if(body.length>LIMIT) {send(e,413,"text/plain","Request exceeds 32 MiB");return;}
                    send(e,200,"application/json",analyze(new String(body,UTF_8)));
                } catch(IllegalArgumentException | IOException ex) {
                    send(e,400,"text/plain","Check image format, matching dimensions (64–2048 px), SAR pair and region bounds.");
                } finally {slots.release();}
                return;
            }
            switch(path) {
                case "/api/health" -> send(e,200,"application/json","{\"ready\":true,\"custom\":"+custom+"}");
                case "/" -> send(e,200,"text/html",Files.readString(Path.of("web/index.html")));
                case "/style.css","/app.js","/scene.js" -> send(e,200,path.endsWith("css")?"text/css":"text/javascript",Files.readString(Path.of("web"+path)));
                default -> send(e,404,"text/plain","Not found");
            }
        } catch(RuntimeException ex) {
            send(e,500,"text/plain","Analysis failed. Check the server log.");
            System.err.println(ex.getClass().getName());
        } finally {e.close();}
    }

    static BufferedImage decode(String value,int w,int h) throws IOException {
        byte[] data=Base64.getDecoder().decode(value);
        try(var stream=ImageIO.createImageInputStream(new ByteArrayInputStream(data))) {
            var readers=ImageIO.getImageReaders(stream);
            if(!readers.hasNext()) throw new IllegalArgumentException();
            var reader=readers.next();
            try {
                if(!Set.of("png","jpeg").contains(reader.getFormatName().toLowerCase(Locale.ROOT)))
                    throw new IllegalArgumentException();
                reader.setInput(stream);
                int x=reader.getWidth(0),y=reader.getHeight(0);
                if(x<64||y<64||x>2048||y>2048||(w!=0&&(x!=w||y!=h))) throw new IllegalArgumentException();
                return reader.read(0);
            } finally {reader.dispose();}
        }
    }

    static String analyze(String body) throws IOException {
        String[] fields=body.split("\n",-1);
        if(fields.length!=5) throw new IllegalArgumentException();
        var a=decode(fields[0],0,0);
        int w=a.getWidth(),h=a.getHeight();
        var b=decode(fields[1],w,h);
        boolean radar=!fields[2].isEmpty();
        if(radar==fields[3].isEmpty()) throw new IllegalArgumentException();
        var ra=radar?decode(fields[2],w,h):null;
        var rb=radar?decode(fields[3],w,h):null;
        var shift=Vision.align(a,b);
        var bounds=new Rectangle(w,h);
        var overlap=bounds.intersection(new Rectangle(-shift.dx(),-shift.dy(),w,h));
        List<Rectangle> regions=new ArrayList<>();
        if(fields[4].isEmpty()) regions=Vision.roofs(a);
        else {
            long pixels=0;
            for(String line:fields[4].split(";")) {
                String[] p=line.split(",");
                if(p.length!=4||regions.size()>=1000) throw new IllegalArgumentException();
                Rectangle r=new Rectangle(Integer.parseInt(p[0]),Integer.parseInt(p[1]),Integer.parseInt(p[2]),Integer.parseInt(p[3]));
                if(!bounds.contains(r)||r.width<3||r.height<3||(pixels+=(long)r.width*r.height)>12000000)
                    throw new IllegalArgumentException();
                regions.add(r);
            }
        }
        var results=new StringJoiner(",");
        int skipped=0;
        for(var r:regions) {
            if(!overlap.contains(r)) {skipped++;continue;}
            double[] x=Vision.features(a,b,r,shift);
            int[] votes=model.votes(x);
            int k=Forest.argmax(votes);
            // SAR inputs are already registered to the pre-event reference grid.
            double sar=radar?Vision.features(ra,rb,r,new Vision.Shift(0,0,0))[0]/255:-1;
            results.add(String.format(Locale.ROOT,
                "{\"x\":%d,\"y\":%d,\"w\":%d,\"h\":%d,\"level\":%d,\"votes\":%d,\"change\":%.4f,\"sar\":%.4f}",
                r.x,r.y,r.width,r.height,k,votes[k],x[2],sar));
        }
        return String.format(Locale.ROOT,
            "{\"width\":%d,\"height\":%d,\"dx\":%d,\"dy\":%d,\"error\":%.2f,\"custom\":%b,\"skipped\":%d,\"regions\":[%s]}",
            w,h,shift.dx(),shift.dy(),shift.error(),custom,skipped,results);
    }
}
