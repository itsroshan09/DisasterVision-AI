import java.nio.file.Path;
import java.util.HashSet;
import javax.imageio.ImageIO;

/** Extract fixed structural features without fitting or selecting a model. */
public class TestFeatures {
    public static void main(String[] args) throws Exception {
        ImageIO.setUseCache(false);
        var rows = FeatureStudy.read(Path.of(args[0]), new HashSet<>()).structure();
        ExportFeatures.write(Path.of(args[1]), rows);
    }
}
