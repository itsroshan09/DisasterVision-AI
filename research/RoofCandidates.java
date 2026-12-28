import java.io.*;
import java.nio.file.*;
import javax.imageio.ImageIO;

/** Batch adapter for the unmodified before-image detector. */
public class RoofCandidates {
    public static void main(String[] args) throws IOException {
        if (args.length != 2) throw new IllegalArgumentException("RoofCandidates images tileList");
        ImageIO.setUseCache(false);
        Path images = Path.of(args[0]);
        int n = 0;
        for (String tile : Files.readAllLines(Path.of(args[1]))) {
            if (!tile.matches("[A-Za-z0-9_-]+")) throw new IOException("Invalid tile name");
            var img = ImageIO.read(images.resolve(tile+"_pre_disaster.png").toFile());
            if (img == null) throw new IOException("Invalid image: "+tile);
            var line = new StringBuilder(tile).append("\t").append(img.getWidth()).append("\t").append(img.getHeight());
            for (var b : Vision.roofs(img))
                line.append("\t").append(b.x).append(",").append(b.y).append(",")
                    .append(b.x+b.width).append(",").append(b.y+b.height);
            System.out.println(line);
            if (++n % 50 == 0) System.err.println("Processed "+n+" validation tiles");
        }
    }
}
